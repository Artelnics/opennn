// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/dataset/yolo_dataset.h"
#include "opennn/core/log.h"
#include "opennn/dataset/yolo_dataset_internal.h"

#include <utility>

#include "opennn/core/io_utilities.h"
#include "opennn/core/json.h"
#include "opennn/core/string_utilities.h"
#include "opennn/dataset/image_processing.h"

namespace opennn
{

using namespace yolo_detail;

namespace
{

Json anchors_to_json(const vector<array<float, 2>>& anchors)
{
    Json result = Json::make_array();
    for (const auto& anchor : anchors)
        result.push_back(json_array(anchor));
    return result;
}

vector<array<float, 2>> anchors_from_json(const Json* source)
{
    vector<array<float, 2>> anchors;
    if (const Json* field = source->find("Anchors"))
        for (const Json& entry : field->as_array())
        {
            const auto& values = entry.as_array();
            throw_if(values.size() != 2, "YoloDataset: each JSON anchor must contain width and height.");
            anchors.push_back({float(values[0].as_double()), float(values[1].as_double())});
        }
    return anchors;
}

int cutout_count_from_json(const Json* source)
{
    const Json* field = source->find("AugCutoutCount");
    if (!field) return 0;
    const double value = field->as_double();
    throw_if(!field->is_number() || !isfinite(value) || value < 0
             || value > numeric_limits<int>::max() || floor(value) != value,
             "AugCutoutCount must be a nonnegative integer within the int range.");
    return int(value);
}

vector<string> read_yolo_classes(const filesystem::path& labels_directory)
{
    // Files are tried in sorted order so every OS picks the same one. Names are
    // trimmed and blank lines skipped, so CRLF files read alike on every OS.
    const auto names_from_directory = [](const filesystem::path& folder) -> vector<string>
    {
        if (!filesystem::is_directory(folder)) return {};

        const vector<filesystem::path> candidates = list_files(folder,
            [](const filesystem::path& path) { return path.extension() == ".names"; });

        for (const filesystem::path& candidate : candidates)
        {
            ifstream classes_stream(candidate);
            throw_if(!classes_stream, "YOLO classes file cannot be opened: {}", candidate.string());

            vector<string> names;
            for (string text; getline(classes_stream, text);)
                if (const string_view name = trim_view(text); !name.empty())
                    names.emplace_back(name);

            if (names.empty()) continue;
            if (candidates.size() > 1)
                logging::info() << "YOLO class names read from " << candidate.string() << "\n";
            return names;
        }

        return {};
    };

    vector<filesystem::path> search_order{labels_directory};
    if (labels_directory.has_parent_path())
        search_order.push_back(labels_directory.parent_path());

    for (const filesystem::path& folder : search_order)
        if (vector<string> found = names_from_directory(folder); !found.empty())
            return found;

    return {};
}

void assign_default_class_names(vector<string>& class_names, Index classes_number)
{
    if (!class_names.empty()) return;

    class_names.resize(size_t(classes_number));
    for (Index i = 0; i < classes_number; ++i)
        class_names[size_t(i)] = to_string(i);
}

filesystem::path label_path_for_image(const filesystem::path& labels_directory,
                                      const filesystem::path& image_path)
{
    filesystem::path label_path = labels_directory / image_path.filename();
    label_path.replace_extension(".txt");
    return label_path;
}

void validate_yolo_class_id(Index class_id,
                            Index classes_number,
                            const filesystem::path& label_path)
{
    throw_if(class_id < 0,
             "YOLO class id {} in {} is invalid; class ids must be non-negative.",
             class_id, label_path.string());

    if (classes_number >= 0)
        throw_if(class_id >= classes_number,
                 "YOLO class id {} in {} is out of range; the classes file defines {} "
                 "classes (valid ids: 0..{}).",
                 class_id, label_path.string(), classes_number, classes_number - 1);
}

vector<YoloDataset::Box> read_yolo_boxes(const filesystem::path& label_path)
{
    ifstream file(label_path);
    if (!file)
        return {};

    vector<YoloDataset::Box> boxes;

    for (string line; getline(file, line);)
    {
        if (trim_view(line).empty()) continue;

        // Written so NaN fails every test: from_chars accepts "nan", and the class
        // id must be a finite integer before it is converted.
        const vector<float> values = parse_number_list<float>(line, "YOLO label");
        throw_if(values.size() != 5 || !(abs(values[0]) < 1.0e9f) || floor(values[0]) != values[0],
                 "Invalid YOLO label line in {}: {}", label_path.string(), line);
        throw_if(!ranges::all_of(values.begin() + 1, values.end(), [](float v) { return v >= 0.0f && v <= 1.0f; }),
                 "YOLO label values out of range in {}: {}", label_path.string(), line);

        boxes.push_back({Index(values[0]), values[1], values[2], values[3], values[4]});
    }

    return boxes;
}

uint64_t hash_sources(const filesystem::path& images_dir,
                      const filesystem::path& labels_dir)
{
    uint64_t hash_value = 1469598103934665603ull;

    auto mix_u64 = [&](uint64_t value)
    {
        for (int i = 0; i < 8; ++i)
        {
            hash_value ^= (value >> (i * 8)) & 0xff;
            hash_value *= 1099511628211ull;
        }
    };

    auto mix_bytes = [&](const void* data, size_t n)
    {
        const uint8_t* byte_pointer = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < n; ++i)
        {
            hash_value ^= byte_pointer[i];
            hash_value *= 1099511628211ull;
        }
    };

    auto mix_path = [&](const filesystem::path& path)
    {
        const string s = path.filename().string();
        mix_u64(uint64_t(s.size()));
        mix_bytes(s.data(), s.size());

        error_code ec;
        const auto size = filesystem::file_size(path, ec);
        mix_u64(ec ? 0ull : uint64_t(size));

        const auto mtime = filesystem::last_write_time(path, ec);
        if (ec)
            mix_u64(0ull);
        else
            mix_u64(uint64_t(mtime.time_since_epoch().count()));
    };

    const vector<filesystem::path> image_paths = list_files(images_dir, is_supported_image_file);
    mix_u64(uint64_t(image_paths.size()));

    for (const auto& image_path : image_paths)
    {
        mix_path(image_path);

        filesystem::path label_path = labels_dir / image_path.filename();
        label_path.replace_extension(".txt");
        if (filesystem::exists(label_path))
            mix_path(label_path);
        else
            mix_u64(0ull);
    }

    return hash_value;
}
vector<array<float, 2>> calculate_yolo_anchors(span<const YoloDataset::Box> labels,
                                               Index boxes_per_cell)
{
    if (boxes_per_cell <= 0)
        return {};

    vector<array<float, 2>> boxes;

    for (const auto& box : labels)
        if (box.w > 0.0f && box.h > 0.0f)
            boxes.push_back({box.w, box.h});

    if (boxes.empty())
        return vector<array<float, 2>>(size_t(boxes_per_cell), {0.1f, 0.1f});

    vector<array<float, 2>> anchors(static_cast<size_t>(boxes_per_cell));
    for (Index i = 0; i < boxes_per_cell; ++i)
        anchors[size_t(i)] = boxes[size_t(i % ssize(boxes))];

    vector<Index> assignments(boxes.size());

    for (Index iteration = 0; iteration < 100; ++iteration)
    {
        bool changed = false;

        for (size_t i = 0; i < boxes.size(); ++i)
        {
            float best_iou = -1.0f;
            Index best_anchor = 0;

            for (Index j = 0; j < boxes_per_cell; ++j)
            {
                const float iou = yolo_iou_wh(boxes[i], anchors[size_t(j)]);
                if (iou > best_iou)
                {
                    best_iou = iou;
                    best_anchor = j;
                }
            }

            changed = changed || assignments[i] != best_anchor;
            assignments[i] = best_anchor;
        }

        vector<array<float, 2>> sums(size_t(boxes_per_cell), {0.0f, 0.0f});
        vector<Index> counts(size_t(boxes_per_cell), 0);

        for (size_t i = 0; i < boxes.size(); ++i)
        {
            const Index a = assignments[i];
            sums[size_t(a)][0] += boxes[i][0];
            sums[size_t(a)][1] += boxes[i][1];
            counts[size_t(a)]++;
        }

        for (Index i = 0; i < boxes_per_cell; ++i)
            if (counts[size_t(i)] > 0)
                anchors[size_t(i)] = {
                    sums[size_t(i)][0] / float(counts[size_t(i)]),
                    sums[size_t(i)][1] / float(counts[size_t(i)])
                };

        if (!changed) break;
    }

    return anchors;
}

string_view read_voc_element(string_view xml,
                             string_view open_tag,
                             string_view close_tag,
                             size_t from = 0)
{
    const size_t a = xml.find(open_tag, from);
    if (a == string::npos) return {};
    const size_t value_start = a + open_tag.size();
    const size_t b = xml.find(close_tag, value_start);
    if (b == string::npos) return {};
    return trim_view(xml.substr(value_start, b - value_start));
}

struct VocBox
{
    string class_name;
    float xmin, ymin, xmax, ymax;
};

struct VocAnnotation
{
    float width = 0.0f;
    float height = 0.0f;
    vector<VocBox> boxes;
};

VocAnnotation parse_voc_xml(const filesystem::path& xml_path)
{
    const string xml = read_text_file(xml_path);

    VocAnnotation annotation;
    const string_view size_block = read_voc_element(xml, "<size>", "</size>");
    annotation.width = parse_float(
        read_voc_element(size_block, "<width>", "</width>"), "VOC annotation: width");
    annotation.height = parse_float(
        read_voc_element(size_block, "<height>", "</height>"), "VOC annotation: height");

    throw_if(annotation.width <= 0.0f || annotation.height <= 0.0f,
             "VOC annotation has invalid size: {}", xml_path.string());

    size_t cursor = 0;
    constexpr string_view obj_open = "<object>";
    constexpr string_view obj_close = "</object>";
    while ((cursor = xml.find(obj_open, cursor)) != string::npos)
    {
        const size_t obj_end = xml.find(obj_close, cursor);
        throw_if(obj_end == string::npos,
                 "Unterminated <object> in {}", xml_path.string());

        const string_view object = string_view(xml).substr(cursor, obj_end - cursor);
        const string_view bbox = read_voc_element(object, "<bndbox>", "</bndbox>");
        VocBox box;
        box.class_name = read_voc_element(object, "<name>", "</name>");
        box.xmin = parse_float(read_voc_element(bbox, "<xmin>", "</xmin>"), "VOC bndbox: xmin");
        box.ymin = parse_float(read_voc_element(bbox, "<ymin>", "</ymin>"), "VOC bndbox: ymin");
        box.xmax = parse_float(read_voc_element(bbox, "<xmax>", "</xmax>"), "VOC bndbox: xmax");
        box.ymax = parse_float(read_voc_element(bbox, "<ymax>", "</ymax>"), "VOC bndbox: ymax");
        annotation.boxes.push_back(box);

        cursor = obj_end + obj_close.size();
    }

    return annotation;
}

const vector<string>& voc_class_names()
{
    static const vector<string> names = {
        "aeroplane", "bicycle", "bird", "boat", "bottle",
        "bus", "car", "cat", "chair", "cow",
        "diningtable", "dog", "horse", "motorbike", "person",
        "pottedplant", "sheep", "sofa", "train", "tvmonitor"
    };
    return names;
}

}

Index YoloDataset::convert_voc_to_yolo(const filesystem::path& voc_root,
                                       const string& image_set,
                                       const filesystem::path& output_labels_dir,
                                       const vector<string>& class_filter)
{
    throw_if(!filesystem::is_directory(voc_root),
             "VOC root is not a directory: {}", voc_root.string());

    const filesystem::path image_set_path =
        voc_root / "ImageSets" / "Main" / (image_set + ".txt");
    throw_if(!filesystem::is_regular_file(image_set_path),
             "VOC image-set file not found: {}",
                    image_set_path.string());

    const filesystem::path annotations_dir = voc_root / "Annotations";
    throw_if(!filesystem::is_directory(annotations_dir),
             "VOC Annotations dir not found: {}",
                    annotations_dir.string());

    filesystem::create_directories(output_labels_dir);

    const vector<string>& selected_classes = [&]() -> const vector<string>&
    {
        if (!class_filter.empty())
            return class_filter;
        return voc_class_names();
    }();

    unordered_map<string, Index> class_index;
    class_index.reserve(selected_classes.size());

    Index next_class_id = 0;
    for (const string& name : selected_classes)
        class_index.insert_or_assign(name, next_class_id++);

    ofstream names_file(output_labels_dir / "voc.names");
    throw_if(!names_file,
             "Cannot write VOC names file in {}",
                    output_labels_dir.string());
    for (const string& class_name : selected_classes)
        names_file << class_name << '\n';
    names_file.close();

    ifstream id_file(image_set_path);
    string image_id;
    Index converted = 0;

    while (id_file >> image_id)
    {
        if (image_id.empty()) continue;

        const filesystem::path xml_path = annotations_dir / (image_id + ".xml");
        if (!filesystem::is_regular_file(xml_path))
            continue;

        const VocAnnotation ann = parse_voc_xml(xml_path);

        vector<pair<Index, array<float, 4>>> label_rows;

        for (const VocBox& box : ann.boxes)
        {
            const auto it = class_index.find(box.class_name);
            if (it == class_index.end())
                continue;
            const float cx = clamp_unit(0.5f * (box.xmin + box.xmax) / ann.width);
            const float cy = clamp_unit(0.5f * (box.ymin + box.ymax) / ann.height);
            const float bw = clamp_unit((box.xmax - box.xmin) / ann.width);
            const float bh = clamp_unit((box.ymax - box.ymin) / ann.height);
            label_rows.emplace_back(it->second, array<float, 4>{cx, cy, bw, bh});
        }

        if (!class_filter.empty() && label_rows.empty())
            continue;

        const filesystem::path out_path = output_labels_dir / (image_id + ".txt");
        ofstream out(out_path);
        throw_if(!out, "Cannot write YOLO label: {}", out_path.string());
        for (const auto& [class_id, values] : label_rows)
            out << class_id << ' ' << values[0] << ' ' << values[1]
                << ' ' << values[2] << ' ' << values[3] << '\n';
        ++converted;
    }

    return converted;
}
YoloDataset::YoloDataset(const filesystem::path& new_images_dir,
                         const filesystem::path& new_labels_dir,
                         const Shape& new_input_shape,
                         Index new_grid_size,
                         Index new_boxes_per_cell,
                         const vector<array<float, 2>>& new_anchors)
{
    set(new_images_dir, new_labels_dir, new_input_shape, new_grid_size,
        new_boxes_per_cell, new_anchors);
}

void YoloDataset::set(const filesystem::path& new_images_dir,
                      const filesystem::path& new_labels_dir,
                      const Shape& new_input_shape,
                      Index new_grid_size,
                      Index new_boxes_per_cell,
                      const vector<array<float, 2>>& new_anchors)
{
    throw_if(new_input_shape.get_rank() != 3,
             "YoloDataset: input_shape must be rank 3.");
    throw_if(new_grid_size <= 0,
             "YoloDataset: grid_size must be positive.");
    throw_if(new_boxes_per_cell < 0,
             "YoloDataset: boxes_per_cell must be non-negative (0 = v8 anchor-free mode).");
    throw_if(!new_anchors.empty() && ssize(new_anchors) != new_boxes_per_cell,
             "YoloDataset: anchors size must equal boxes_per_cell.");

    invalidate_data();
    // Caches store the base grid; optional target layouts are encoded from boxes.
    head_grid_sizes.clear();
    head_anchors.clear();
    boxes_per_head = 0;
    v8_mode = false;

    images_directory = new_images_dir;
    labels_directory = new_labels_dir;
    data_path = images_directory;
    storage_mode = StorageMode::BinaryFile;
    input_shape = new_input_shape;
    grid_size = new_grid_size;
    boxes_per_cell = new_boxes_per_cell;
    image_record_bytes = input_shape.size();
    class_names = read_yolo_classes(labels_directory);

    // One cache per input size, so runs at several resolutions keep theirs.
    const filesystem::path legacy_folder = images_directory / ".cache";
    const filesystem::path cache_folder = cache_directory.empty()
        ? legacy_folder
        : cache_directory / (images_directory.filename().string() + ".cache");
    const string size = format("{}x{}x{}.bin", input_shape[0], input_shape[1], input_shape[2]);
    image_cache_path = cache_folder / ("yolo_images_" + size);
    boxes_cache_path = cache_folder / ("yolo_boxes_" + size);

    // Earlier versions kept one cache per folder under fixed names and a target
    // cache: adopt the first two (try_open_cache still checks their shape).
    for (const auto& [legacy, current] : {pair{"yolo_images.bin", image_cache_path},
                                          pair{"yolo_boxes.bin", boxes_cache_path},
                                          pair{"yolo_targets.bin", filesystem::path()}})
    {
        error_code ignored;
        if (!current.empty() && !filesystem::exists(current, ignored))
            filesystem::rename(legacy_folder / legacy, current, ignored);
        filesystem::remove(legacy_folder / legacy, ignored);
        filesystem::remove(legacy_folder / (string(legacy) + ".tmp"), ignored);
    }

    images_ram = {};

    image_filenames = list_files(images_directory, is_supported_image_file);

    open_or_build_cache(new_anchors);
}

void YoloDataset::set_storage_mode(StorageMode new_storage_mode)
{
    // Assigning releases the memory; clear() would keep the whole copy allocated.
    if (new_storage_mode == StorageMode::Matrix)
        load_cache_to_ram();
    else
        images_ram = {};

    Dataset::set_storage_mode(new_storage_mode);
}

void YoloDataset::open_or_build_cache(const vector<array<float, 2>>& requested_anchors)
{
    if (!try_open_cache())
    {
        image_cache_reader.close();
        build_cache();
    }

    // Classes and anchors come from the cached boxes: a new anchor set costs one
    // k-means pass, which over the same boxes gives the anchors a build would.
    Index max_class_id = -1;
    for (const Box& box : cached_boxes)
        max_class_id = max(max_class_id, box.class_id);

    classes_number = class_names.empty() ? max_class_id + 1 : ssize(class_names);
    throw_if(classes_number <= 0, "YoloDataset: cannot infer classes_number.");
    assign_default_class_names(class_names, classes_number);

    anchors = requested_anchors.empty()
        ? calculate_yolo_anchors(cached_boxes, boxes_per_cell)
        : requested_anchors;

    setup_metadata(ssize(image_filenames));
}

bool YoloDataset::try_open_cache()
{
    if (!filesystem::exists(image_cache_path) || !filesystem::exists(boxes_cache_path))
        return false;

    try
    {
        image_cache_reader.open(image_cache_path);
        FileReader boxes_reader;
        boxes_reader.open(boxes_cache_path);

        YoloImageCacheHeader image_header{};
        YoloBoxesCacheHeader boxes_header{};
        image_cache_reader.read_at(span(&image_header, 1), 0);
        boxes_reader.read_at(span(&boxes_header, 1), 0);

        if (memcmp(image_header.magic, YOLO_IMAGE_MAGIC, 8) != 0
        ||  memcmp(boxes_header.magic, YOLO_BOXES_MAGIC, 8) != 0
        ||  image_header.version != YOLO_CACHE_VERSION
        ||  boxes_header.version != YOLO_CACHE_VERSION
        ||  Index(image_header.height) != input_shape[0]
        ||  Index(image_header.width) != input_shape[1]
        ||  Index(image_header.channels) != input_shape[2]
        ||  image_header.record_bytes != uint64_t(image_record_bytes)
        ||  image_header.samples != boxes_header.samples
        ||  boxes_header.samples != image_filenames.size()
        ||  image_cache_reader.file_size() != sizeof(YoloImageCacheHeader)
                                              + image_header.samples * image_header.record_bytes
        ||  boxes_reader.file_size() != boxes_header.boxes_byte_offset
                                        + boxes_header.total_boxes * sizeof(YoloBoxRecord)
        ||  image_header.sources_hash != hash_sources(images_directory, labels_directory))
            return false;

        vector<uint64_t> offsets(size_t(boxes_header.samples + 1));
        boxes_reader.read_at(span(offsets), boxes_header.offsets_byte_offset);
        if (offsets.front() != 0 || offsets.back() != boxes_header.total_boxes || !ranges::is_sorted(offsets))
            return false;

        vector<YoloBoxRecord> records(size_t(boxes_header.total_boxes));
        if (!records.empty())
            boxes_reader.read_at(span(records), boxes_header.boxes_byte_offset);

        const Index known_classes = class_names.empty() ? Index(-1) : ssize(class_names);
        vector<Box> boxes(records.size());
        for (size_t i = 0; i + 1 < offsets.size(); ++i)
        {
            const filesystem::path label_path = label_path_for_image(labels_directory, image_filenames[i]);
            for (size_t j = size_t(offsets[i]); j < size_t(offsets[i + 1]); ++j)
            {
                const YoloBoxRecord& record = records[j];
                validate_yolo_class_id(record.class_id, known_classes, label_path);
                boxes[j] = {record.class_id, record.x, record.y, record.w, record.h};
            }
        }

        boxes_offsets = std::move(offsets);
        cached_boxes = std::move(boxes);
        return true;
    }
    catch (const exception& error)
    {
        if (display)
            logging::info() << "YOLO cache " << image_cache_path.string() << " is rebuilt: " << error.what() << "\n";
        return false;
    }
}

void YoloDataset::build_cache()
{
    const vector<filesystem::path>& image_paths = image_filenames;
    throw_if(image_paths.empty(),
             "YoloDataset: no images found in {}", images_directory.string());

    // Labels are checked first, so a bad label fails before the old caches are
    // deleted or any image is decoded. Boxes are projected once each image's
    // size is known.
    const Index known_classes = class_names.empty() ? Index(-1) : ssize(class_names);
    vector<vector<Box>> labels(image_paths.size());
    Index unlabelled = 0;
    bool has_boxes = false;

    for (size_t i = 0; i < image_paths.size(); ++i)
    {
        const filesystem::path label_path = label_path_for_image(labels_directory, image_paths[i]);
        if (!filesystem::exists(label_path))
        {
            ++unlabelled;
            continue;
        }
        labels[i] = read_yolo_boxes(label_path);
        for (const Box& box : labels[i])
            validate_yolo_class_id(box.class_id, known_classes, label_path);
        has_boxes = has_boxes || !labels[i].empty();
    }

    throw_if(class_names.empty() && !has_boxes,
             "YoloDataset: cannot infer classes_number.");

    // A missing label file means background, and every image in the folder is a
    // sample: a wrong labels path would otherwise train on background silently.
    if (unlabelled > 0)
        logging::warning() << "YoloDataset: " << unlabelled << " of " << image_paths.size()
                           << " images have no label file in " << labels_directory.string()
                           << " and are used as background.\n";

    const filesystem::path cache_folder = image_cache_path.parent_path();
    filesystem::create_directories(cache_folder);
    FileWriter::discard_abandoned(cache_folder);

    // Both files are written again whole: remove the old ones, and any left by a
    // run killed while writing them, so their space counts as free.
    for (const filesystem::path& old_cache : {image_cache_path, boxes_cache_path})
    {
        error_code ignored;
        filesystem::remove(old_cache, ignored);
        filesystem::remove(old_cache.string() + ".tmp", ignored);
    }

    uint64_t total_boxes = 0;
    for (const auto& sample_boxes : labels) total_boxes += sample_boxes.size();

    // Each image is stored uncompressed at the input size, often ten times the
    // size of the image files, so check the cache fits before building it.
    const uintmax_t samples = image_paths.size();
    throw_if_not_enough_disk_space(cache_folder,
                                   sizeof(YoloImageCacheHeader) + samples * uintmax_t(image_record_bytes)
                                   + sizeof(YoloBoxesCacheHeader) + (samples + 1) * sizeof(uint64_t)
                                   + total_boxes * sizeof(YoloBoxRecord),
                                   "the image cache");

    FileWriter image_writer(image_cache_path);

    YoloImageCacheHeader image_header{};
    memcpy(image_header.magic, YOLO_IMAGE_MAGIC, 8);
    image_header.version = YOLO_CACHE_VERSION;
    image_header.height = uint32_t(input_shape[0]);
    image_header.width = uint32_t(input_shape[1]);
    image_header.channels = uint32_t(input_shape[2]);
    image_header.samples = uint64_t(image_paths.size());
    image_header.record_bytes = uint64_t(image_record_bytes);
    image_header.sources_hash = hash_sources(images_directory, labels_directory);
    image_writer.write(span(&image_header, 1));

    vector<uint8_t> pixels(static_cast<size_t>(image_record_bytes));

    for (size_t i = 0; i < image_paths.size(); ++i)
    {
        Tensor3 image = load_image(image_paths[i]);

        if (image.dimension(2) == 1 && input_shape[2] == 3)
        {
            // Grayscale source for an RGB model: replicate the single channel.
            Tensor3 rgb = image.broadcast(array<Index, 3>{1, 1, 3});
            image = std::move(rgb);
        }

        throw_if(image.dimension(2) != input_shape[2],
                 "YoloDataset: channel mismatch in {} (got {} channels, expected {})",
                        image_paths[i].string(), image.dimension(2), input_shape[2]);

        const YoloLetterbox letterbox(image.dimension(0), image.dimension(1), input_shape[0], input_shape[1]);
        const Tensor3 prepared = letterbox.prepare_image(image);

        for (Box& box : labels[i])
            letterbox.project_box(box.x, box.y, box.w, box.h);

        Map<Array<uint8_t, Dynamic, 1>>(pixels.data(), image_record_bytes) =
            (Map<const Array<float, Dynamic, 1>>(prepared.data(), image_record_bytes)
                .max(0.0f).min(255.0f) + 0.5f).cast<uint8_t>();

        image_writer.write(span(pixels));

        if (display && (i % 1000 == 0 || i + 1 == image_paths.size()))
            display_progress_bar(Index(i + 1), ssize(image_paths));
    }

    image_writer.commit();

    FileWriter boxes_writer(boxes_cache_path);

    YoloBoxesCacheHeader boxes_header{};
    memcpy(boxes_header.magic, YOLO_BOXES_MAGIC, 8);
    boxes_header.version = YOLO_CACHE_VERSION;
    boxes_header.samples = uint64_t(image_paths.size());
    boxes_header.total_boxes = total_boxes;
    boxes_header.offsets_byte_offset = sizeof(YoloBoxesCacheHeader);
    boxes_header.boxes_byte_offset = boxes_header.offsets_byte_offset
        + (boxes_header.samples + 1) * sizeof(uint64_t);

    boxes_writer.write(span(&boxes_header, 1));

    vector<uint64_t> offsets(image_paths.size() + 1, 0);
    for (size_t i = 0; i < image_paths.size(); ++i)
        offsets[i + 1] = offsets[i] + labels[i].size();
    boxes_writer.write(span(offsets));

    for (const auto& sample_boxes : labels)
        for (const auto& box : sample_boxes)
        {
            const YoloBoxRecord rec{int32_t(box.class_id), box.x, box.y, box.w, box.h};
            boxes_writer.write(span(&rec, 1));
        }

    boxes_writer.commit();

    // Opened through the same checks as an existing cache, so files changed by
    // another process while this one was building are not read as its own.
    throw_if(!try_open_cache(),
             "YoloDataset: the images or labels in {} changed while their cache was built.",
             images_directory.string());

    if (display)
        logging::info() << "\nYOLO cache built (" << samples << " samples).\n";
}

void YoloDataset::setup_metadata(Index new_samples_number)
{
    samples_number = new_samples_number;
    clear_fold_split();
    uint64_t maximum = 0;
    for (size_t i = 1; i < boxes_offsets.size(); ++i)
        maximum = max(maximum, boxes_offsets[i] - boxes_offsets[i - 1]);
    throw_if(maximum > uint64_t(numeric_limits<Index>::max() / 20),
             "YOLO box count exceeds the supported target size.");
    max_boxes_per_image = Index(maximum);

    cache_input_shape = input_shape;
    cache_image_record_bytes = image_record_bytes;

    variables.assign(2, Variable());

    Variable& image_variable = variables[0];
    image_variable.name = "image";
    image_variable.role = VariableRole::Input;
    image_variable.type = VariableType::Numeric;
    image_variable.scaler = ScalerMethod::None;
    image_variable.features = input_shape.size();

    Variable& target_variable = variables[1];
    target_variable.name = "yolo_target";
    target_variable.role = VariableRole::Target;
    target_variable.type = VariableType::Numeric;
    target_variable.scaler = ScalerMethod::None;
    update_target_layout();

    sample_roles.assign(size_t(samples_number), SampleRole::Training);
    split_samples_random();
}

void YoloDataset::load_cache_to_ram()
{
    const size_t image_bytes = size_t(samples_number) * size_t(cache_image_record_bytes);
    if (samples_number == 0 || images_ram.size() == image_bytes)
        return;

    throw_if(!image_cache_reader.is_open(),
             "YoloDataset::load_cache_to_ram: image cache is not open.");

    vector<uint8_t> loaded_images(image_bytes);
    image_cache_reader.read_at(span(loaded_images), sizeof(YoloImageCacheHeader));
    images_ram = std::move(loaded_images);
}

void YoloDataset::to_JSON(Json& json) const
{
    Json& dataset_json = json.append_object("YoloDataset");
    Json& source_json = dataset_json.append_object("DataSource");
    source_json.set({
        {"ImagesPath", images_directory.string()},
        {"LabelsPath", labels_directory.string()},
        {"StorageMode", get_storage_mode_string()},
        {"Height", input_shape[0]},
        {"Width", input_shape[1]},
        {"Channels", input_shape[2]},
        {"GridSize", grid_size},
        {"BoxesPerCell", boxes_per_cell},
        {"Anchors", anchors_to_json(anchors)},
        {"V8Mode", v8_mode},
        {"DisplayConfidenceThreshold", display_confidence_threshold},
        {"AugEnabled",    augmentation_policy.enabled    ? 1 : 0},
        {"AugJitter",     augmentation_policy.jitter},
        {"AugExposure",   augmentation_policy.exposure},
        {"AugSaturation", augmentation_policy.saturation},
        {"AugHue",        augmentation_policy.hue},
        {"AugFlip",       augmentation_policy.flip    ? 1 : 0},
        {"AugMosaic",     augmentation_policy.mosaic  ? 1 : 0},
        {"AugCutoutCount", augmentation_policy.cutout_count},
        {"AugCutoutMaxSizeRatio", augmentation_policy.cutout_max_size_ratio},
        {"AugFactor",     augmentation_policy.factor}
    });
    Json& heads_json = source_json.append_member("MultiScaleHeads", Json::make_array());
    for (size_t head = 0; head < head_grid_sizes.size(); ++head)
    {
        Json& item = heads_json.push_back(Json::make_object());
        item.set({{"GridSize", head_grid_sizes[head]},
                             {"Anchors", anchors_to_json(head_anchors[head])}});
    }
    variables_to_JSON(dataset_json);
    samples_to_JSON(dataset_json);
}

void YoloDataset::from_JSON(const Json& document)
{
    const Json* yolo_element = get_json_root(document, "YoloDataset");
    const Json* source = require_json_field(yolo_element, "DataSource");

    AugmentationPolicy parsed_policy;
    parsed_policy.enabled    = source->has("AugEnabled")    ? (read_json_index(source, "AugEnabled")    != 0) : false;
    parsed_policy.jitter     = source->has("AugJitter")     ? read_json_float(source, "AugJitter")     : 0.2f;
    parsed_policy.exposure   = source->has("AugExposure")   ? read_json_float(source, "AugExposure")   : 1.5f;
    parsed_policy.saturation = source->has("AugSaturation") ? read_json_float(source, "AugSaturation") : 1.5f;
    parsed_policy.hue        = source->has("AugHue")        ? read_json_float(source, "AugHue")        : 0.1f;
    parsed_policy.flip       = source->has("AugFlip")       ? (read_json_index(source, "AugFlip")      != 0) : true;
    parsed_policy.mosaic     = source->has("AugMosaic")     ? (read_json_index(source, "AugMosaic")    != 0) : false;
    parsed_policy.cutout_count = cutout_count_from_json(source);
    parsed_policy.cutout_max_size_ratio = read_json_float(source, "AugCutoutMaxSizeRatio", 0.04f);
    parsed_policy.factor = read_json_index(source, "AugFactor", 1);

    vector<Index> grid_sizes;
    vector<vector<array<float, 2>>> per_head_anchors;
    if (const Json* heads = source->find("MultiScaleHeads"))
        for (const Json& head : heads->as_array())
        {
            grid_sizes.push_back(read_json_index(&head, "GridSize"));
            per_head_anchors.push_back(anchors_from_json(&head));
        }

    const string storage = source->has("StorageMode") ? read_json_string(source, "StorageMode") : "BinaryFile";

    // set() rescans the folder and replaces the caches, so whatever the document
    // can be rejected for is checked first, on a dataset without samples.
    YoloDataset probe;
    probe.set_augmentation_policy(parsed_policy);
    probe.set_storage_mode(storage);
    if (!grid_sizes.empty()) probe.set_multi_scale_heads(grid_sizes, per_head_anchors);

    set(read_json_string(source, "ImagesPath"),
        read_json_string(source, "LabelsPath"),
        {read_json_index(source, "Height"),
         read_json_index(source, "Width"),
         read_json_index(source, "Channels")},
        read_json_index(source, "GridSize"),
        read_json_index(source, "BoxesPerCell"),
        anchors_from_json(source));

    if (!grid_sizes.empty())
        set_multi_scale_heads(grid_sizes, per_head_anchors);
    set_v8_mode(read_json_bool(source, "V8Mode", false));
    set_storage_mode(storage);
    display_confidence_threshold = read_json_float(source, "DisplayConfidenceThreshold", display_confidence_threshold);
    set_augmentation_policy(parsed_policy);

    const Json* samples_element = yolo_element->find("Samples");
    if (samples_element && saved_samples_match_source(yolo_element, "YoloDataset"))
        samples_from_JSON(samples_element);
}

}
