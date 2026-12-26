// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "opennn/dataset/image_processing.h"

#include <cstdio>
#include <fstream>
#include <numbers>
#include <zlib.h>
extern "C" {
#include <jpeglib.h>
}

using namespace opennn;

TEST(ImageProcessingTest, IsSupportedImageFile)
{
    EXPECT_TRUE(is_supported_image_file("photo.bmp"));
    EXPECT_TRUE(is_supported_image_file("photo.png"));
    EXPECT_TRUE(is_supported_image_file("photo.jpg"));
    EXPECT_TRUE(is_supported_image_file("photo.jpeg"));

    EXPECT_TRUE(is_supported_image_file("PHOTO.BMP"));
    EXPECT_TRUE(is_supported_image_file("PHOTO.PNG"));
    EXPECT_TRUE(is_supported_image_file("PHOTO.JPG"));

    EXPECT_FALSE(is_supported_image_file("data.csv"));
    EXPECT_FALSE(is_supported_image_file("model.txt"));
    EXPECT_FALSE(is_supported_image_file("noextension"));
    EXPECT_FALSE(is_supported_image_file("archive.gif"));

    // macOS metadata files are hidden and are not images, whatever their extension.
    EXPECT_FALSE(is_supported_image_file("._photo.jpg"));
    EXPECT_FALSE(is_supported_image_file("class/._photo.BMP"));
    EXPECT_FALSE(is_supported_image_file(".hidden.png"));
    EXPECT_FALSE(is_supported_image_file(".DS_Store"));
    EXPECT_TRUE(is_supported_image_file(".cache/photo.png"));
}

TEST(ImageProcessingTest, ResizeIdentitySameSize)
{
    const Index height = 3;
    const Index width = 3;
    const Index channels = 1;

    Tensor3 input(height, width, channels);
    for (Index y = 0; y < height; ++y)
        for (Index x = 0; x < width; ++x)
            input(y, x, 0) = float(y * width + x);

    const Tensor3 output = resize_image(input, height, width);

    ASSERT_EQ(output.dimension(0), height);
    ASSERT_EQ(output.dimension(1), width);
    ASSERT_EQ(output.dimension(2), channels);

    for (Index y = 0; y < height; ++y)
        for (Index x = 0; x < width; ++x)
            EXPECT_NEAR(output(y, x, 0), input(y, x, 0), 1e-5f);
}

TEST(ImageProcessingTest, ResizeConstantPreservesValue)
{
    const Index in_height = 2;
    const Index in_width = 2;
    const Index channels = 3;

    Tensor3 input(in_height, in_width, channels);
    input.setConstant(7.5f);

    const Tensor3 output = resize_image(input, 5, 4);

    ASSERT_EQ(output.dimension(0), 5);
    ASSERT_EQ(output.dimension(1), 4);
    ASSERT_EQ(output.dimension(2), channels);

    for (Index i = 0; i < output.size(); ++i)
        EXPECT_NEAR(output.data()[i], 7.5f, 1e-5f);
}

TEST(ImageProcessingTest, ResizeKeepsTopLeftCorner)
{
    const Index in_height = 4;
    const Index in_width = 4;
    const Index channels = 1;

    Tensor3 input(in_height, in_width, channels);
    input.setConstant(0.0f);
    input(0, 0, 0) = 100.0f;

    const Tensor3 output = resize_image(input, 8, 8);

    EXPECT_NEAR(output(0, 0, 0), 100.0f, 1e-5f);
}

TEST(ImageProcessingTest, ResizeUpsamplingMidpointInterpolation)
{
    const Index channels = 1;

    Tensor3 input(1, 2, channels);
    input(0, 0, 0) = 0.0f;
    input(0, 1, 0) = 10.0f;

    const Tensor3 output = resize_image(input, 1, 3);

    ASSERT_EQ(output.dimension(1), 3);

    EXPECT_NEAR(output(0, 0, 0), 0.0f, 1e-5f);
    EXPECT_GT(output(0, 1, 0), 0.0f);
    EXPECT_LT(output(0, 1, 0), 10.0f);
    EXPECT_NEAR(output(0, 1, 0), 6.6666667f, 1e-4f);
    EXPECT_NEAR(output(0, 2, 0), 10.0f, 1e-5f);
}

static ImageAffineTransform rotation(float degrees)
{
    const float radians = -degrees * numbers::pi_v<float> / 180.0f;
    ImageAffineTransform transform;
    transform.cosine = cos(radians);
    transform.sine = sin(radians);
    return transform;
}

static Tensor3 numbered_image(Index height, Index width, Index channels)
{
    Tensor3 image(height, width, channels);
    for (Index i = 0; i < image.size(); ++i)
        image.data()[i] = float(i + 1);
    return image;
}

static Tensor3 transformed(const Tensor3& image, const ImageAffineTransform& transform)
{
    Tensor3 output(image.dimension(0), image.dimension(1), image.dimension(2));
    output.setConstant(-1.0f);
    transform_image(image.data(), output.data(), image.dimension(0), image.dimension(1), image.dimension(2), transform);
    return output;
}

static void expect_equal_images(const Tensor3& actual, const Tensor3& expected)
{
    ASSERT_EQ(actual.size(), expected.size());
    for (Index i = 0; i < actual.size(); ++i)
        EXPECT_EQ(actual.data()[i], expected.data()[i]) << "value " << i;
}

TEST(ImageProcessingTest, TransformMirrorsColumns)
{
    Tensor3 image(2, 3, 1);
    for (Index y = 0; y < 2; ++y)
        for (Index x = 0; x < 3; ++x)
            image(y, x, 0) = float(x);

    ImageAffineTransform mirror;
    mirror.flip_x = true;
    const Tensor3 output = transformed(image, mirror);

    for (Index y = 0; y < 2; ++y)
        for (Index x = 0; x < 3; ++x)
            EXPECT_EQ(output(y, x, 0), float(2 - x));
}

TEST(ImageProcessingTest, TransformMirrorsRows)
{
    Tensor3 image(3, 2, 1);
    for (Index y = 0; y < 3; ++y)
        for (Index x = 0; x < 2; ++x)
            image(y, x, 0) = float(y);

    ImageAffineTransform mirror;
    mirror.flip_y = true;
    const Tensor3 output = transformed(image, mirror);

    for (Index y = 0; y < 3; ++y)
        for (Index x = 0; x < 2; ++x)
            EXPECT_EQ(output(y, x, 0), float(2 - y));
}

TEST(ImageProcessingTest, MirroringTwiceIsIdentity)
{
    const Tensor3 image = numbered_image(4, 3, 3);

    for (const auto [flip_x, flip_y] : {pair{true, false}, pair{false, true}, pair{true, true}})
    {
        ImageAffineTransform mirror;
        mirror.flip_x = flip_x;
        mirror.flip_y = flip_y;
        expect_equal_images(transformed(transformed(image, mirror), mirror), image);
    }
}

TEST(ImageProcessingTest, IdentityTransformCopiesTheImage)
{
    const Tensor3 image = numbered_image(2, 3, 2);
    expect_equal_images(transformed(image, ImageAffineTransform{}), image);
}

TEST(ImageProcessingTest, TranslateXMovesColumnsAndClearsTheEdge)
{
    Tensor3 image(1, 4, 1);
    for (Index x = 0; x < 4; ++x)
        image(0, x, 0) = float(x + 1);

    for (const auto& [shift, expected] : {pair{Index(1), std::array<float, 4>{0.0f, 1.0f, 2.0f, 3.0f}},
                                          pair{Index(-1), std::array<float, 4>{2.0f, 3.0f, 4.0f, 0.0f}}})
    {
        ImageAffineTransform translation;
        translation.shift_x = shift;
        const Tensor3 output = transformed(image, translation);

        for (Index x = 0; x < 4; ++x)
            EXPECT_EQ(output(0, x, 0), expected[size_t(x)]) << "shift " << shift << ", x " << x;
    }
}

TEST(ImageProcessingTest, TranslateYMovesRowsAndClearsTheEdge)
{
    Tensor3 image(4, 1, 1);
    for (Index y = 0; y < 4; ++y)
        image(y, 0, 0) = float(y + 1);

    for (const auto& [shift, expected] : {pair{Index(1), std::array<float, 4>{0.0f, 1.0f, 2.0f, 3.0f}},
                                          pair{Index(-1), std::array<float, 4>{2.0f, 3.0f, 4.0f, 0.0f}}})
    {
        ImageAffineTransform translation;
        translation.shift_y = shift;
        const Tensor3 output = transformed(image, translation);

        for (Index y = 0; y < 4; ++y)
            EXPECT_EQ(output(y, 0, 0), expected[size_t(y)]) << "shift " << shift << ", y " << y;
    }
}

TEST(ImageProcessingTest, TranslateXPreservesChannels)
{
    const Tensor3 image = numbered_image(1, 3, 3);

    ImageAffineTransform translation;
    translation.shift_x = 1;
    const Tensor3 output = transformed(image, translation);

    for (Index c = 0; c < 3; ++c)
    {
        EXPECT_EQ(output(0, 0, c), 0.0f);
        EXPECT_EQ(output(0, 1, c), image(0, 0, c));
        EXPECT_EQ(output(0, 2, c), image(0, 1, c));
    }
}

TEST(ImageProcessingTest, ShiftBeyondTheImageClearsIt)
{
    Tensor3 image(3, 2, 1);
    image.setConstant(9.0f);

    for (const auto [shift_x, shift_y] : {pair{Index(5), Index(0)}, pair{Index(0), Index(-7)}})
    {
        ImageAffineTransform translation;
        translation.shift_x = shift_x;
        translation.shift_y = shift_y;
        const Tensor3 output = transformed(image, translation);

        for (Index i = 0; i < output.size(); ++i)
            EXPECT_EQ(output.data()[i], 0.0f);
    }
}

TEST(ImageProcessingTest, RotateFullCircleApproximatesInput)
{
    Tensor3 image(5, 5, 1);
    image.setConstant(3.0f);

    EXPECT_EQ(transformed(image, rotation(360.0f))(2, 2, 0), 3.0f);
}

TEST(ImageProcessingTest, RotateOutOfBoundsFillsZero)
{
    Tensor3 image(4, 4, 1);
    image.setConstant(5.0f);

    const Tensor3 output = transformed(image, rotation(45.0f));

    EXPECT_EQ(output(0, 0, 0), 0.0f);
    EXPECT_EQ(output(2, 2, 0), 5.0f);
}

// Pixel centres rotate onto pixel centres, so quarter turns lose and repeat nothing.
TEST(ImageProcessingTest, QuarterTurnsArePermutations)
{
    for (const auto [height, width] : {pair{Index(5), Index(5)}, pair{Index(6), Index(6)}, pair{Index(6), Index(8)}})
    {
        const Tensor3 image = numbered_image(height, width, 2);

        vector<uint8_t> bytes(static_cast<size_t>(image.size()));
        ranges::transform(span(image.data(), bytes.size()), bytes.begin(), [](float value) { return uint8_t(value); });
        Tensor3 from_bytes(height, width, 2);
        transform_image(bytes.data(), from_bytes.data(), height, width, 2, rotation(180.0f));

        const Tensor3 half_turn = transformed(image, rotation(180.0f));
        expect_equal_images(from_bytes, half_turn);

        for (Index y = 0; y < height; ++y)
            for (Index x = 0; x < width; ++x)
                for (Index c = 0; c < 2; ++c)
                    EXPECT_EQ(half_turn(y, x, c), image(height - 1 - y, width - 1 - x, c));

        if (height != width) continue;

        const Tensor3 quarter_turn = transformed(image, rotation(90.0f));
        const Tensor3 three_quarters = transformed(image, rotation(270.0f));

        for (Index y = 0; y < height; ++y)
            for (Index x = 0; x < width; ++x)
                for (Index c = 0; c < 2; ++c)
                {
                    EXPECT_EQ(quarter_turn(y, x, c), image(width - 1 - x, y, c));
                    EXPECT_EQ(three_quarters(y, x, c), image(x, height - 1 - y, c));
                }
    }
}

// The order of the CUDA affine kernel: translate, then rotate, then mirror the source pixel.
TEST(ImageProcessingTest, TransformTranslatesThenRotatesThenMirrors)
{
    const Tensor3 image = numbered_image(4, 6, 1);

    ImageAffineTransform transform = rotation(180.0f);
    transform.flip_x = true;
    transform.shift_x = 1;
    const Tensor3 output = transformed(image, transform);

    for (Index y = 0; y < 4; ++y)
        for (Index x = 0; x < 6; ++x)
            EXPECT_EQ(output(y, x, 0), x == 0 ? 0.0f : image(3 - y, x - 1, 0));
}

static filesystem::path image_test_folder()
{
    const filesystem::path folder = filesystem::temp_directory_path() / "opennn_image_processing_test";
    filesystem::create_directories(folder);
    return folder;
}

// An 8-bit PNG whose row y uses filter y % 5, so the decoder meets every filter.
static void write_png(const filesystem::path& path, Index width, Index height, uint8_t color_type,
                      const vector<uint8_t>& pixels, const vector<uint8_t>& palette = {})
{
    const Index bytes_per_pixel = ssize(pixels) / (width * height);
    const Index row_bytes = width * bytes_per_pixel;
    vector<uint8_t> filtered;

    for (Index y = 0; y < height; ++y)
    {
        const int filter = int(y % 5);
        filtered.push_back(uint8_t(filter));
        const uint8_t* const row = pixels.data() + y * row_bytes;

        for (Index i = 0; i < row_bytes; ++i)
        {
            const int a = i >= bytes_per_pixel ? row[i - bytes_per_pixel] : 0;
            const int b = y > 0 ? row[i - row_bytes] : 0;
            const int c = y > 0 && i >= bytes_per_pixel ? row[i - row_bytes - bytes_per_pixel] : 0;
            const int p = a + b - c;
            const int paeth = abs(p - a) <= abs(p - b) && abs(p - a) <= abs(p - c) ? a
                            : abs(p - b) <= abs(p - c) ? b : c;
            const int predictor[] = {0, a, b, (a + b) / 2, paeth};
            filtered.push_back(uint8_t(row[i] - predictor[filter]));
        }
    }

    uLongf compressed_size = compressBound(uLong(filtered.size()));
    vector<uint8_t> compressed(compressed_size);
    ASSERT_EQ(compress(compressed.data(), &compressed_size, filtered.data(), uLong(filtered.size())), Z_OK);
    compressed.resize(compressed_size);

    ofstream file(path, ios::binary);
    const auto write_be32 = [&file](uint32_t value)
    {
        const char bytes[] = {char(value >> 24), char(value >> 16), char(value >> 8), char(value)};
        file.write(bytes, 4);
    };
    const auto write_chunk = [&](const char* type, const vector<uint8_t>& data)
    {
        vector<uint8_t> chunk(type, type + 4);
        chunk.insert(chunk.end(), data.begin(), data.end());
        write_be32(uint32_t(data.size()));
        file.write(reinterpret_cast<const char*>(chunk.data()), streamsize(chunk.size()));
        write_be32(uint32_t(crc32(0, chunk.data(), uInt(chunk.size()))));
    };

    file.write("\x89PNG\r\n\x1a\n", 8);
    write_chunk("IHDR", {0, 0, 0, uint8_t(width), 0, 0, 0, uint8_t(height), 8, color_type, 0, 0, 0});
    if (!palette.empty()) write_chunk("PLTE", palette);
    write_chunk("IDAT", compressed);
    write_chunk("IEND", {});
}

TEST(ImageProcessingTest, PngDecoderReadsEveryColorTypeAndFilter)
{
    const Index width = 7;
    const Index height = 6;
    const vector<uint8_t> palette{10, 20, 30, 40, 50, 60, 70, 80, 90, 250, 240, 230};

    // Color type, stored bytes per pixel, decoded channels.
    for (const auto [color_type, stored, channels] : {tuple{0, 1, 1}, tuple{2, 3, 3}, tuple{3, 1, 3},
                                                       tuple{4, 2, 1}, tuple{6, 4, 3}})
    {
        vector<uint8_t> pixels(size_t(width * height * stored));
        for (size_t i = 0; i < pixels.size(); ++i)
            pixels[i] = color_type == 3 ? uint8_t(i % 4) : uint8_t((i * 37 + i / 5 * 11) % 256);

        const filesystem::path path = image_test_folder() / ("type_" + to_string(color_type) + ".png");
        write_png(path, width, height, uint8_t(color_type), pixels, color_type == 3 ? palette : vector<uint8_t>{});

        const Tensor3 image = load_image(path);
        ASSERT_EQ(image.dimension(0), height);
        ASSERT_EQ(image.dimension(1), width);
        ASSERT_EQ(image.dimension(2), channels);

        for (Index pixel = 0; pixel < width * height; ++pixel)
            for (Index c = 0; c < channels; ++c)
            {
                const uint8_t* const stored_pixel = pixels.data() + pixel * stored;
                const float expected = color_type == 3 ? palette[size_t(stored_pixel[0]) * 3 + size_t(c)] : stored_pixel[c];
                EXPECT_EQ(image.data()[pixel * channels + c], expected) << "color type " << color_type << ", pixel " << pixel;
            }

        filesystem::remove(path);
    }
}

// A uniform JPEG at quality 100: every block holds only its DC term, so values survive within rounding.
static void write_uniform_jpeg(const filesystem::path& path, J_COLOR_SPACE input_space, int components,
                               J_COLOR_SPACE file_space, bool adobe_marker, const vector<uint8_t>& color)
{
    constexpr JDIMENSION size = 16;
    vector<uint8_t> row;
    for (JDIMENSION x = 0; x < size; ++x)
        row.insert(row.end(), color.begin(), color.end());

    jpeg_compress_struct cinfo{};
    jpeg_error_mgr error{};
    cinfo.err = jpeg_std_error(&error);
    jpeg_create_compress(&cinfo);

    unsigned char* buffer = nullptr;
    unsigned long buffer_size = 0;
    jpeg_mem_dest(&cinfo, &buffer, &buffer_size);

    cinfo.image_width = size;
    cinfo.image_height = size;
    cinfo.input_components = components;
    cinfo.in_color_space = input_space;
    jpeg_set_defaults(&cinfo);
    jpeg_set_colorspace(&cinfo, file_space);
    cinfo.write_Adobe_marker = adobe_marker;
    jpeg_set_quality(&cinfo, 100, TRUE);
    jpeg_start_compress(&cinfo, TRUE);

    JSAMPROW row_pointer = row.data();
    while (cinfo.next_scanline < cinfo.image_height)
        jpeg_write_scanlines(&cinfo, &row_pointer, 1);

    jpeg_finish_compress(&cinfo);
    ofstream(path, ios::binary).write(reinterpret_cast<const char*>(buffer), streamsize(buffer_size));
    jpeg_destroy_compress(&cinfo);
    free(buffer);
}

TEST(ImageProcessingTest, JpegDecoderReadsGrayRgbCmykAndYcck)
{
    const vector<uint8_t> ink{200, 100, 50, 128};

    // Adobe files store inverted CMYK, read as C * K / 255; plain CMYK as (255 - C) * (255 - K) / 255.
    const auto adobe = [&](size_t c) { return float(ink[c] * ink[3]) / 255.0f; };
    const auto plain = [&](size_t c) { return float((255 - ink[c]) * (255 - ink[3])) / 255.0f; };

    struct Case { const char* name; J_COLOR_SPACE input; int components; J_COLOR_SPACE file; bool adobe; vector<uint8_t> color; vector<float> expected; };
    const vector<Case> cases{
        {"gray", JCS_GRAYSCALE, 1, JCS_GRAYSCALE, false, {90}, {90.0f}},
        {"rgb", JCS_RGB, 3, JCS_YCbCr, false, {200, 100, 50}, {200.0f, 100.0f, 50.0f}},
        {"cmyk", JCS_CMYK, 4, JCS_CMYK, true, ink, {adobe(0), adobe(1), adobe(2)}},
        {"ycck", JCS_CMYK, 4, JCS_YCCK, true, ink, {adobe(0), adobe(1), adobe(2)}},
        {"cmyk_without_adobe_marker", JCS_CMYK, 4, JCS_CMYK, false, ink, {plain(0), plain(1), plain(2)}}};

    for (const Case& test : cases)
    {
        const filesystem::path path = image_test_folder() / (string(test.name) + ".jpg");
        write_uniform_jpeg(path, test.input, test.components, test.file, test.adobe, test.color);

        const Tensor3 image = load_image(path);
        ASSERT_EQ(image.dimension(2), ssize(test.expected)) << test.name;

        for (Index i = 0; i < image.size(); ++i)
            EXPECT_NEAR(image.data()[i], test.expected[size_t(i % ssize(test.expected))], 2.0f) << test.name << ", value " << i;

        filesystem::remove(path);
    }
}
