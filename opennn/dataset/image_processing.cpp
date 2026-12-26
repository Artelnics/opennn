// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/dataset/image_processing.h"
#include "opennn/core/io_utilities.h"
#include "opennn/core/string_utilities.h"
#include "opennn/core/tensor_types.h"

#include <algorithm>
#include <cctype>
#include <csetjmp>
#include <cstdio>
#include <limits>
#include <zlib.h>
extern "C" {
#include <jpeglib.h>
}

namespace opennn
{

namespace {

struct RGBQuad
{
    uint8_t blue;
    uint8_t green;
    uint8_t red;
    uint8_t reserved;
};

struct BmpHeader
{
    Index height = 0;
    Index width = 0;
    Index channels = 0;
    uint32_t bfOffBits = 0;
    uint16_t biBitCount = 0;
    int bytes_per_pixel = 0;
    long long row_stride = 0;
    bool top_down = false;
    bool is_grayscale = false;
    vector<RGBQuad> palette;
};

struct PngHeader
{
    Index height = 0;
    Index width = 0;
    Index channels = 0;
    uint8_t bit_depth = 0;
    uint8_t color_type = 0;
    int bytes_per_pixel = 0;
    vector<uint8_t> palette;
};

void read_image_file(const filesystem::path& path, vector<uint8_t>& buffer)
{
    FileReader file;
    file.open(path);

    const uint64_t size = file.file_size();
    throw_if(size < 8,
             "File too small to be an image: {}", path.string());

    buffer.resize(static_cast<size_t>(size));
    file.read_at(span(buffer), 0);
}

bool has_png_signature(const vector<uint8_t>& buffer)
{
    static constexpr uint8_t signature[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    return buffer.size() >= 8 && equal(begin(signature), end(signature), buffer.begin());
}

bool has_bmp_signature(const vector<uint8_t>& buffer)
{
    return buffer.size() >= 2 && buffer[0] == 'B' && buffer[1] == 'M';
}

uint32_t read_be32(const uint8_t* p)
{
    return (uint32_t(p[0]) << 24)
         | (uint32_t(p[1]) << 16)
         | (uint32_t(p[2]) << 8)
         |  uint32_t(p[3]);
}

BmpHeader parse_bmp_header(const vector<uint8_t>& buffer, const string& path_str)
{
    throw_if(buffer.size() < 54,
             "File too small to be a BMP: {}", path_str);

    const auto read_u16 = [&](int offset) { return static_cast<uint16_t>(buffer[offset] | (buffer[offset+1] << 8)); };
    const auto read_u32 = [&](int offset) { return static_cast<uint32_t>(buffer[offset] | (buffer[offset+1] << 8) | (buffer[offset+2] << 16) | (buffer[offset+3] << 24)); };

    throw_if(read_u16(0) != 0x4D42,
             "Not a BMP file (invalid signature 'BM'): {}", path_str);

    BmpHeader h;
    h.bfOffBits = read_u32(10);
    const uint32_t biSize = read_u32(14);

    throw_if(biSize != 40,
             "Unsupported BMP DIB header size in file: {}", path_str);

    const int32_t biWidth = static_cast<int32_t>(read_u32(18));
    const int32_t biHeight_signed = static_cast<int32_t>(read_u32(22));
    const uint16_t biPlanes = read_u16(26);
    h.biBitCount = read_u16(28);
    const uint32_t biCompression = read_u32(30);
    const uint32_t biClrUsed = read_u32(46);

    throw_if(biWidth <= 0 || biHeight_signed == 0 || biPlanes != 1 || biCompression != 0,
             "Invalid or unsupported BMP format in file: {}", path_str);
    throw_if(h.biBitCount != 8 && h.biBitCount != 24 && h.biBitCount != 32,
             "Unsupported BMP bit count: {}", h.biBitCount);

    h.is_grayscale = false;

    if (h.biBitCount == 8)
    {
        const uint32_t num_palette_colors = biClrUsed ? biClrUsed : 256;
        throw_if(num_palette_colors > 256,
                 "Invalid palette size for 8-bit BMP.");

        h.palette.assign(256, RGBQuad{});
        h.is_grayscale = true;

        throw_if(size_t(14 + biSize) + size_t(num_palette_colors) * 4 > buffer.size(),
                 "Corrupted BMP: palette exceeds file size: {}", path_str);

        uint32_t pal_offset = 14 + biSize;
        for (uint32_t i = 0; i < num_palette_colors; ++i)
        {
            h.palette[i].blue     = buffer[pal_offset++];
            h.palette[i].green    = buffer[pal_offset++];
            h.palette[i].red      = buffer[pal_offset++];
            h.palette[i].reserved = buffer[pal_offset++];

            if (h.palette[i].red != h.palette[i].green || h.palette[i].red != h.palette[i].blue)
                h.is_grayscale = false;
        }
    }

    h.height = abs(biHeight_signed);
    h.width = biWidth;
    h.channels = (h.biBitCount == 8 && h.is_grayscale) ? 1 : 3;
    h.top_down = (biHeight_signed < 0);
    h.bytes_per_pixel = (h.biBitCount == 32) ? 4 : (h.biBitCount == 24) ? 3 : 1;
    h.row_stride = ((h.width * h.bytes_per_pixel + 3) / 4) * 4;

    throw_if(h.bfOffBits + h.row_stride * h.height > Index(buffer.size()),
             "Corrupted BMP: Pixel data exceeds file size.");

    return h;
}

void decode_bmp_pixels(const vector<uint8_t>& buffer, const BmpHeader& h, float* dst)
{
    const uint8_t* const pixel_data = buffer.data() + h.bfOffBits;

    for (Index y = 0; y < h.height; ++y)
    {
        const Index tensor_y = h.top_down ? y : (h.height - 1 - y);
        const uint8_t* const row_ptr = pixel_data + y * h.row_stride;
        const Index row_start_index = tensor_y * h.width * h.channels;

        if (h.biBitCount == 24 || h.biBitCount == 32)
        {
            for (Index x = 0; x < h.width; ++x)
            {
                const uint8_t* const p = row_ptr + x * h.bytes_per_pixel;
                const Index pi = row_start_index + x * h.channels;
                dst[pi + 0] = float(p[2]);
                dst[pi + 1] = float(p[1]);
                dst[pi + 2] = float(p[0]);
            }
        }
        else if (h.biBitCount == 8)
        {
            if (h.channels == 1)
            {
                for (Index x = 0; x < h.width; ++x)
                    dst[row_start_index + x] = float(h.palette[row_ptr[x]].red);
            }
            else
            {
                for (Index x = 0; x < h.width; ++x)
                {
                    const RGBQuad& c = h.palette[row_ptr[x]];
                    const Index pi = row_start_index + x * 3;
                    dst[pi + 0] = float(c.red);
                    dst[pi + 1] = float(c.green);
                    dst[pi + 2] = float(c.blue);
                }
            }
        }
    }
}

uint8_t paeth_predictor(uint8_t a, uint8_t b, uint8_t c)
{
    const int p = int(a) + int(b) - int(c);
    const int pa = abs(p - int(a));
    const int pb = abs(p - int(b));
    const int pc = abs(p - int(c));

    if (pa <= pb && pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

PngHeader parse_png_chunks(const vector<uint8_t>& buffer,
                           vector<uint8_t>& compressed,
                           const string& path_str)
{
    throw_if(!has_png_signature(buffer),
             "Not a PNG file: {}", path_str);

    compressed.clear();

    PngHeader h;
    bool saw_ihdr = false;
    size_t pos = 8;

    while (pos + 12 <= buffer.size())
    {
        const uint32_t length = read_be32(buffer.data() + pos);
        pos += 4;

        throw_if(pos + 4 + size_t(length) + 4 > buffer.size(),
                 "Corrupted PNG chunk in file: {}", path_str);

        const string_view type(reinterpret_cast<const char*>(buffer.data() + pos), 4);
        pos += 4;
        const uint8_t* const data = buffer.data() + pos;

        if (type == "IHDR")
        {
            throw_if(length != 13,
                     "Invalid PNG IHDR in file: {}", path_str);

            h.width = Index(read_be32(data));
            h.height = Index(read_be32(data + 4));
            h.bit_depth = data[8];
            h.color_type = data[9];
            const uint8_t compression = data[10];
            const uint8_t filter = data[11];
            const uint8_t interlace = data[12];

            if (h.width <= 0 || h.height <= 0 || h.bit_depth != 8
             || compression != 0 || filter != 0 || interlace != 0)
                throw runtime_error(format("Unsupported PNG format in file: {}", path_str));

            switch (h.color_type)
            {
                case 0: h.channels = 1; h.bytes_per_pixel = 1; break;
                case 2: h.channels = 3; h.bytes_per_pixel = 3; break;
                case 3: h.channels = 3; h.bytes_per_pixel = 1; break;
                case 4: h.channels = 1; h.bytes_per_pixel = 2; break;
                case 6: h.channels = 3; h.bytes_per_pixel = 4; break;
                default:
                    throw runtime_error(format("Unsupported PNG color type {} in file: {}",
                                               h.color_type, path_str));
            }

            saw_ihdr = true;
        }
        else if (type == "PLTE")
            h.palette.assign(data, data + length);
        else if (type == "IDAT")
            compressed.insert(compressed.end(), data, data + length);
        else if (type == "IEND")
            break;

        pos += size_t(length) + 4;
    }

    throw_if(!saw_ihdr || compressed.empty(),
             "Incomplete PNG file: {}", path_str);

    throw_if(h.color_type == 3 && (h.palette.empty() || h.palette.size() % 3 != 0),
             "PNG palette missing or invalid in file: {}", path_str);

    return h;
}

void inflate_png_data_into(const vector<uint8_t>& compressed,
                            const PngHeader& h,
                            vector<uint8_t>& inflated,
                            const string& path_str)
{
    const size_t row_bytes = size_t(h.width) * size_t(h.bytes_per_pixel);
    const size_t expected_size = size_t(h.height) * (row_bytes + 1);

    inflated.resize(expected_size);
    uLongf actual_size = uLongf(expected_size);

    const int zlib_status = uncompress(inflated.data(), &actual_size,
                                       compressed.data(), uLong(compressed.size()));

    throw_if(zlib_status != Z_OK || actual_size != expected_size,
             "Cannot decompress PNG image: {}", path_str);
}

void unfilter_png_rows_into(const vector<uint8_t>& inflated,
                             const PngHeader& h,
                             vector<uint8_t>& unfiltered,
                             const string& path_str)
{
    const Index row_bytes = h.width * h.bytes_per_pixel;
    unfiltered.resize(size_t(h.height) * size_t(row_bytes));

    size_t src = 0;
    for (Index y = 0; y < h.height; ++y)
    {
        const uint8_t filter_type = inflated[src++];
        uint8_t* row = unfiltered.data() + size_t(y) * size_t(row_bytes);
        const uint8_t* const prev = y > 0 ? row - row_bytes : nullptr;

        for (Index x = 0; x < row_bytes; ++x)
        {
            const uint8_t raw = inflated[src++];
            const uint8_t left = x >= h.bytes_per_pixel ? row[x - h.bytes_per_pixel] : 0;
            const uint8_t up = prev ? prev[x] : 0;
            const uint8_t up_left = (prev && x >= h.bytes_per_pixel)
                                  ? prev[x - h.bytes_per_pixel]
                                  : 0;

            switch (filter_type)
            {
                case 0: row[x] = raw; break;
                case 1: row[x] = uint8_t(raw + left); break;
                case 2: row[x] = uint8_t(raw + up); break;
                case 3: row[x] = uint8_t(raw + uint8_t((uint16_t(left) + uint16_t(up)) / 2)); break;
                case 4: row[x] = uint8_t(raw + paeth_predictor(left, up, up_left)); break;
                default:
                    throw runtime_error(format("Unsupported PNG row filter in file: {}", path_str));
            }
        }
    }
}

template <typename WritePixel>
void decode_png_rows(const PngHeader& h,
                     const uint8_t* unfiltered,
                     float* dst,
                     WritePixel&& write_pixel)
{
    for (Index y = 0; y < h.height; ++y)
    {
        const uint8_t* const row = unfiltered + size_t(y) * size_t(h.width) * size_t(h.bytes_per_pixel);

        for (Index x = 0; x < h.width; ++x)
            write_pixel(row + size_t(x) * size_t(h.bytes_per_pixel),
                        dst + (y * h.width + x) * h.channels);
    }
}

void decode_png_pixels(const PngHeader& h,
                       const vector<uint8_t>& compressed,
                       vector<uint8_t>& inflated,
                       vector<uint8_t>& unfiltered,
                       float* dst,
                       const string& path_str)
{
    inflate_png_data_into(compressed, h, inflated, path_str);
    unfilter_png_rows_into(inflated, h, unfiltered, path_str);

    switch (h.color_type)
    {
        case 0:
        case 4:
            decode_png_rows(h, unfiltered.data(), dst,
                            [](const uint8_t* p, float* out)
            {
                out[0] = float(p[0]);
            });
            break;
        case 2:
        case 6:
            decode_png_rows(h, unfiltered.data(), dst,
                            [](const uint8_t* p, float* out)
            {
                out[0] = float(p[0]);
                out[1] = float(p[1]);
                out[2] = float(p[2]);
            });
            break;
        case 3:
            decode_png_rows(h, unfiltered.data(), dst,
                            [&](const uint8_t* p, float* out)
            {
                const size_t pal = size_t(p[0]) * 3;
                throw_if(pal + 2 >= h.palette.size(),
                         "PNG palette index out of range.");

                out[0] = float(h.palette[pal + 0]);
                out[1] = float(h.palette[pal + 1]);
                out[2] = float(h.palette[pal + 2]);
            });
            break;
    }
}

struct JpegErrorManager
{
    struct jpeg_error_mgr pub;
    jmp_buf jmp;
    char message[JMSG_LENGTH_MAX] = {0};
};

void jpeg_error_exit(j_common_ptr cinfo)
{
    JpegErrorManager* err = reinterpret_cast<JpegErrorManager*>(cinfo->err);
    (*cinfo->err->format_message)(cinfo, err->message);
    longjmp(err->jmp, 1);
}

void jpeg_output_silent(j_common_ptr) {}

bool has_jpeg_signature(const vector<uint8_t>& buffer)
{
    return buffer.size() >= 3 && buffer[0] == 0xFF && buffer[1] == 0xD8 && buffer[2] == 0xFF;
}

void decode_jpeg_pixels(const vector<uint8_t>& buffer,
                        Tensor3& image,
                        const string& path_for_error)
{
    throw_if(buffer.size() > size_t(numeric_limits<unsigned long>::max()),
             "JPEG input is too large to decode: {}", path_for_error);
    const unsigned long buffer_size = static_cast<unsigned long>(buffer.size());

    jpeg_decompress_struct cinfo{};
    JpegErrorManager err{};
    cinfo.err = jpeg_std_error(&err.pub);
    err.pub.error_exit = jpeg_error_exit;
    err.pub.output_message = jpeg_output_silent;

    volatile bool header_read = false;

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4611)
#endif
    if (setjmp(err.jmp))
    {
        jpeg_destroy_decompress(&cinfo);
        throw runtime_error(header_read
            ? format("JPEG decode failed for {}: {}", path_for_error, err.message)
            : format("JPEG header read failed for {}: {}", path_for_error, err.message));
    }
#ifdef _MSC_VER
#pragma warning(pop)
#endif

    jpeg_create_decompress(&cinfo);
    jpeg_mem_src(&cinfo, buffer.data(), buffer_size);

    if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK)
    {
        jpeg_destroy_decompress(&cinfo);
        throw runtime_error(format("JPEG: missing or corrupt header in {}", path_for_error));
    }

    header_read = true;

    // libjpeg decodes CMYK and YCCK only to CMYK. Adobe files store it inverted, which Photoshop, PIL
    // and torchvision turn into RGB as C * K / 255.
    const bool cmyk = cinfo.jpeg_color_space == JCS_CMYK || cinfo.jpeg_color_space == JCS_YCCK;
    cinfo.out_color_space = cmyk ? JCS_CMYK : cinfo.num_components == 1 ? JCS_GRAYSCALE : JCS_RGB;
    jpeg_start_decompress(&cinfo);

    const Index channels = cmyk ? 3 : Index(cinfo.output_components);

    try
    {
        image.resize(Index(cinfo.output_height), Index(cinfo.output_width), channels);
    }
    catch (...)
    {
        jpeg_destroy_decompress(&cinfo);
        throw;
    }

    float* dst = image.data();

    if (cinfo.output_components <= 0
        || cinfo.output_width > numeric_limits<JDIMENSION>::max() / JDIMENSION(cinfo.output_components))
    {
        jpeg_destroy_decompress(&cinfo);
        throw runtime_error(format("JPEG row is too large to decode: {}", path_for_error));
    }

    const JDIMENSION row_samples = cinfo.output_width * JDIMENSION(cinfo.output_components);
    const size_t row_bytes = size_t(row_samples);
    JSAMPARRAY row = (*cinfo.mem->alloc_sarray)(
        reinterpret_cast<j_common_ptr>(&cinfo), JPOOL_IMAGE, row_samples, 1);

    while (cinfo.output_scanline < cinfo.output_height)
    {
        const Index y = cinfo.output_scanline;
        jpeg_read_scanlines(&cinfo, row, 1);
        float* dst_row = dst + y * Index(cinfo.output_width) * channels;

        if (!cmyk)
            Map<Array<float, Dynamic, 1>>(dst_row, Index(row_bytes)) =
                Map<const Array<uint8_t, Dynamic, 1>>(row[0], Index(row_bytes)).cast<float>();
        else
            for (JDIMENSION x = 0; x < cinfo.output_width; ++x)
            {
                const JSAMPLE* const ink = row[0] + 4 * size_t(x);
                for (int c = 0; c < 3; ++c)
                    dst_row[3 * x + c] = float(cinfo.saw_Adobe_marker
                        ? (ink[c] * ink[3] + 127) / 255
                        : ((255 - ink[c]) * (255 - ink[3]) + 127) / 255);
            }
    }

    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
}

void copy_image_to_expected_shape(const Tensor3& source,
                                  float* dst,
                                  Index expected_height,
                                  Index expected_width,
                                  Index expected_channels,
                                  const string& path_for_error)
{
    const Index source_height = source.dimension(0);
    const Index source_width = source.dimension(1);

    Tensor3 resized;
    const Tensor3* image = &source;

    if (source_height != expected_height || source_width != expected_width)
    {
        resized = resize_image(source, expected_height, expected_width);
        image = &resized;
    }

    const Index channels = image->dimension(2);
    const Index pixels = expected_height * expected_width;

    if (channels == expected_channels)
    {
        copy_n(image->data(), pixels * expected_channels, dst);
        return;
    }

    if (channels == 1 && expected_channels == 3)
    {
        const float* const src = image->data();
        for (Index i = 0; i < pixels; ++i)
        {
            dst[3 * i + 0] = src[i];
            dst[3 * i + 1] = src[i];
            dst[3 * i + 2] = src[i];
        }
        return;
    }

    if (channels == 3 && expected_channels == 1)
    {
        const float* const src = image->data();
        for (Index i = 0; i < pixels; ++i)
            dst[i] = (src[3 * i + 0] + src[3 * i + 1] + src[3 * i + 2]) / 3.0f;
        return;
    }

    throw runtime_error(format("Channel mismatch in image: {}", path_for_error));
}

}

bool is_supported_image_file(const filesystem::path& path)
{
    // A hidden file is never an image. macOS writes an AppleDouble "._name.jpg"
    // next to every file it copies to an exFAT, FAT or network volume: it keeps
    // the image's extension but holds metadata, and load_image rejects it.
    if (path.filename().string().starts_with('.'))
        return false;

    string extension = path.extension().string();
    ranges::transform(extension, extension.begin(),
                      [](unsigned char c) { return char(tolower(c)); });

    return contains({".bmp", ".png", ".jpg", ".jpeg"}, extension);
}

Tensor3 load_image(const filesystem::path& path)
{
    vector<uint8_t> buffer;

    read_image_file(path, buffer);

    if (has_bmp_signature(buffer))
    {
        const BmpHeader h = parse_bmp_header(buffer, path.string());

        Tensor3 image(h.height, h.width, h.channels);
        decode_bmp_pixels(buffer, h, image.data());

        return image;
    }

    if (has_png_signature(buffer))
    {
        vector<uint8_t> compressed;
        vector<uint8_t> inflated;
        vector<uint8_t> unfiltered;
        const PngHeader h = parse_png_chunks(buffer, compressed, path.string());

        Tensor3 image(h.height, h.width, h.channels);
        decode_png_pixels(h, compressed, inflated, unfiltered,
                          image.data(), path.string());

        return image;
    }

    if (has_jpeg_signature(buffer))
    {
        Tensor3 image;
        decode_jpeg_pixels(buffer, image, path.string());
        return image;
    }

    throw runtime_error(format("Unsupported image file: {}", path.string()));
}

void load_image(const filesystem::path& path,
                float* dst,
                Index expected_height,
                Index expected_width,
                Index expected_channels)
{
    const Tensor3 image = load_image(path);

    copy_image_to_expected_shape(image, dst, expected_height, expected_width,
                                 expected_channels, path.string());
}

Tensor3 resize_image(const Tensor3& input_image,
                     Index output_height,
                     Index output_width)
{
    const Index input_height = input_image.dimension(0);
    const Index input_width = input_image.dimension(1);
    const Index channels = input_image.dimension(2);

    Tensor3 output_image(output_height, output_width, channels);

    const float scale_y = static_cast<float>(input_height) / output_height;
    const float scale_x = static_cast<float>(input_width) / output_width;

    vector<Index> x0(output_width), x1(output_width);
    vector<float> x_weight(output_width);

    for (Index x = 0; x < output_width; ++x)
    {
        const float in_x = x * scale_x;
        x0[x] = min<Index>(static_cast<Index>(in_x), input_width - 1);
        x1[x] = min<Index>(x0[x] + 1, input_width - 1);
        x_weight[x] = in_x - static_cast<float>(x0[x]);
    }

    const Index pixels_count = output_height * output_width;

    #pragma omp parallel for
    for (Index pixel = 0; pixel < pixels_count; ++pixel)
    {
        const Index y = pixel / output_width;
        const Index x = pixel % output_width;
        const float in_y = y * scale_y;
        const Index y0 = min<Index>(static_cast<Index>(in_y), input_height - 1);
        const Index y1 = min<Index>(y0 + 1, input_height - 1);
        const float y_weight = in_y - static_cast<float>(y0);

        const Index x0_value = x0[x];
        const Index x1_value = x1[x];
        const float x_weight_value = x_weight[x];

        for (Index c = 0; c < channels; ++c)
            output_image(y, x, c) = bilinear_blend(input_image(y0, x0_value, c),
                                                   input_image(y0, x1_value, c),
                                                   input_image(y1, x0_value, c),
                                                   input_image(y1, x1_value, c),
                                                   x_weight_value, y_weight);
    }

    return output_image;
}

template<typename Pixel>
void transform_image(const Pixel* input, float* output, Index height, Index width, Index channels,
                     const ImageAffineTransform& transform)
{
    const Index row_size = width * channels;

    // Without rotation every output row copies one source row, mirrored or not.
    if (transform.sine == 0.0f && transform.cosine == 1.0f)
    {
        const Index first = clamp(transform.shift_x, Index(0), width);
        const Index last = clamp(width + transform.shift_x, Index(0), width);

        for (Index y = 0; y < height; ++y)
        {
            float* const row = output + y * row_size;
            const Index source_y = y - transform.shift_y;

            if (source_y < 0 || source_y >= height)
            {
                fill_n(row, row_size, 0.0f);
                continue;
            }

            const Pixel* const source = input + (transform.flip_y ? height - 1 - source_y : source_y) * row_size;
            fill_n(row, first * channels, 0.0f);
            fill_n(row + last * channels, (width - last) * channels, 0.0f);

            if (!transform.flip_x)
                for (Index i = first * channels; i < last * channels; ++i)
                    row[i] = float(source[i - transform.shift_x * channels]);
            else
                for (Index x = first; x < last; ++x)
                    for (Index c = 0; c < channels; ++c)
                        row[x * channels + c] = float(source[(width - 1 - x + transform.shift_x) * channels + c]);
        }
        return;
    }

    // Pixel centres rotate about the image centre, so quarter turns are exact permutations. Each product
    // is rounded on its own, as in the CUDA kernel, so a fused multiply-add on the host cannot move a
    // pixel across a sampling boundary.
    const float center_x = float(width) / 2.0f;
    const float center_y = float(height) / 2.0f;
    vector<float> cosine_x(static_cast<size_t>(width)), sine_x(static_cast<size_t>(width));
    vector<float> cosine_y(static_cast<size_t>(height)), sine_y(static_cast<size_t>(height));

    for (Index x = 0; x < width; ++x)
    {
        const float u = float(x) + 0.5f - center_x;
        cosine_x[size_t(x)] = transform.cosine * u;
        sine_x[size_t(x)] = transform.sine * u;
    }

    for (Index y = 0; y < height; ++y)
    {
        const float v = float(y) + 0.5f - center_y;
        cosine_y[size_t(y)] = transform.cosine * v;
        sine_y[size_t(y)] = transform.sine * v;
    }

    for (Index y = 0; y < height; ++y)
    {
        const Index shifted_y = y - transform.shift_y;

        for (Index x = 0; x < width; ++x)
        {
            float* const pixel = output + y * row_size + x * channels;
            const Index shifted_x = x - transform.shift_x;

            if (shifted_x >= 0 && shifted_x < width && shifted_y >= 0 && shifted_y < height)
            {
                const float source_x = cosine_x[size_t(shifted_x)] - sine_y[size_t(shifted_y)] + center_x;
                const float source_y = sine_x[size_t(shifted_x)] + cosine_y[size_t(shifted_y)] + center_y;

                if (source_x >= 0.0f && source_x < float(width) && source_y >= 0.0f && source_y < float(height))
                {
                    const Index column = transform.flip_x ? width - 1 - Index(source_x) : Index(source_x);
                    const Index row = transform.flip_y ? height - 1 - Index(source_y) : Index(source_y);
                    const Pixel* const source = input + row * row_size + column * channels;

                    for (Index c = 0; c < channels; ++c)
                        pixel[c] = float(source[c]);

                    continue;
                }
            }

            fill_n(pixel, channels, 0.0f);
        }
    }
}

template void transform_image(const uint8_t*, float*, Index, Index, Index, const ImageAffineTransform&);
template void transform_image(const float*, float*, Index, Index, Index, const ImageAffineTransform&);

}
