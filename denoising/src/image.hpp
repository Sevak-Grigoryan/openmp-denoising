// image.hpp — grayscale image, PGM read/write, synthetic test image
#pragma once
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

struct Image {
    int w = 0, h = 0;
    std::vector<float> px;  // pixel values in [0, 1], row-major

    Image() = default;
    Image(int w_, int h_) : w(w_), h(h_), px(size_t(w_) * size_t(h_), 0.0f) {}

    float& at(int x, int y) { return px[size_t(y) * w + x]; }
    float at(int x, int y) const { return px[size_t(y) * w + x]; }

    // Access with clamp-to-edge for coordinates outside the image.
    float get(int x, int y) const {
        x = std::clamp(x, 0, w - 1);
        y = std::clamp(y, 0, h - 1);
        return px[size_t(y) * w + x];
    }
};

// Largest per-pixel difference; 0 means the images are bit-for-bit equal.
// Used to check that the parallel result is the same as the 1-thread result.
inline float max_abs_diff(const Image& a, const Image& b) {
    if (a.w != b.w || a.h != b.h) return INFINITY;
    float m = 0.0f;
    for (size_t i = 0; i < a.px.size(); ++i) m = std::max(m, std::fabs(a.px[i] - b.px[i]));
    return m;
}

// Reads one header token, skipping whitespace and '#' comments.
inline std::string pgm_token(std::istream& in) {
    std::string tok;
    char c;
    while (in.get(c)) {
        if (c == '#' && tok.empty()) {
            std::string skip;
            std::getline(in, skip);
            continue;
        }
        if (std::isspace(static_cast<unsigned char>(c))) {
            if (!tok.empty()) break;  // exactly one whitespace consumed after the token
            continue;
        }
        tok += c;
    }
    return tok;
}

// Loads a PGM image (P5 binary or P2 text, 8 or 16 bit).
inline Image load_pgm(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    const std::string magic = pgm_token(in);
    if (magic != "P5" && magic != "P2")
        throw std::runtime_error(path + ": only PGM (P2/P5) is supported");
    const int w = std::stoi(pgm_token(in));
    const int h = std::stoi(pgm_token(in));
    const int maxv = std::stoi(pgm_token(in));
    if (w <= 0 || h <= 0 || maxv <= 0 || maxv > 65535)
        throw std::runtime_error(path + ": bad PGM header");

    Image img(w, h);
    const float scale = 1.0f / float(maxv);
    if (magic == "P5") {
        const size_t bytes = img.px.size() * (maxv < 256 ? 1 : 2);
        std::vector<unsigned char> buf(bytes);
        in.read(reinterpret_cast<char*>(buf.data()), std::streamsize(bytes));
        if (!in) throw std::runtime_error(path + ": truncated pixel data");
        for (size_t i = 0; i < img.px.size(); ++i) {
            const int v = maxv < 256 ? buf[i] : (buf[2 * i] << 8) | buf[2 * i + 1];
            img.px[i] = float(v) * scale;
        }
    } else {
        for (auto& p : img.px) p = float(std::stoi(pgm_token(in))) * scale;
    }
    return img;
}

// Saves as 8-bit binary PGM (P5).
inline void save_pgm(const std::string& path, const Image& img) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    out << "P5\n" << img.w << " " << img.h << "\n255\n";
    std::vector<unsigned char> buf(img.px.size());
    for (size_t i = 0; i < buf.size(); ++i)
        buf[i] = static_cast<unsigned char>(std::lround(std::clamp(img.px[i], 0.0f, 1.0f) * 255.0f));
    out.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size()));
}

// --- BMP: Windows opens it without extra software, and Paint can save any photo as BMP ---

inline uint32_t rd_u32(const unsigned char* p) { return p[0] | (p[1] << 8) | (p[2] << 16) | (uint32_t(p[3]) << 24); }
inline uint16_t rd_u16(const unsigned char* p) { return uint16_t(p[0] | (p[1] << 8)); }
inline void wr_u32(unsigned char* p, uint32_t v) { for (int i = 0; i < 4; ++i) p[i] = (v >> (8 * i)) & 0xFF; }

// Loads an uncompressed 24- or 32-bit BMP and converts it to grayscale.
inline Image load_bmp(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<unsigned char> f((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (f.size() < 54 || f[0] != 'B' || f[1] != 'M') throw std::runtime_error(path + ": not a BMP file");
    const uint32_t offset = rd_u32(&f[10]);
    const int w = int(rd_u32(&f[18]));
    const int hs = int(rd_u32(&f[22]));
    const int bpp = rd_u16(&f[28]);
    const uint32_t comp = rd_u32(&f[30]);
    if ((bpp != 24 && bpp != 32) || !(comp == 0 || (comp == 3 && bpp == 32)) || w <= 0 || hs == 0)
        throw std::runtime_error(path + ": only uncompressed 24/32-bit BMP is supported (re-save it in Paint)");
    const int h = hs < 0 ? -hs : hs;
    const size_t bytespp = size_t(bpp / 8);
    const size_t stride = (size_t(w) * bytespp + 3) & ~size_t(3);
    if (offset + stride * size_t(h) > f.size()) throw std::runtime_error(path + ": truncated BMP");
    Image img(w, h);
    for (int y = 0; y < h; ++y) {
        const int src_row = hs > 0 ? h - 1 - y : y;  // positive height = stored bottom-up
        const unsigned char* row = &f[offset + stride * size_t(src_row)];
        for (int x = 0; x < w; ++x) {
            const unsigned char* q = row + size_t(x) * bytespp;  // B, G, R
            img.at(x, y) = (0.114f * q[0] + 0.587f * q[1] + 0.299f * q[2]) / 255.0f;
        }
    }
    return img;
}

// Saves as a 24-bit grayscale BMP.
inline void save_bmp(const std::string& path, const Image& img) {
    const size_t stride = (size_t(img.w) * 3 + 3) & ~size_t(3);
    const size_t data = stride * size_t(img.h);
    std::vector<unsigned char> f(54 + data, 0);
    f[0] = 'B'; f[1] = 'M';
    wr_u32(&f[2], uint32_t(f.size()));
    wr_u32(&f[10], 54);
    wr_u32(&f[14], 40);
    wr_u32(&f[18], uint32_t(img.w));
    wr_u32(&f[22], uint32_t(img.h));
    f[26] = 1;
    f[28] = 24;
    wr_u32(&f[34], uint32_t(data));
    for (int y = 0; y < img.h; ++y) {
        unsigned char* row = &f[54 + stride * size_t(img.h - 1 - y)];
        for (int x = 0; x < img.w; ++x) {
            const auto v = static_cast<unsigned char>(std::lround(std::clamp(img.at(x, y), 0.0f, 1.0f) * 255.0f));
            row[3 * x] = row[3 * x + 1] = row[3 * x + 2] = v;
        }
    }
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    out.write(reinterpret_cast<const char*>(f.data()), std::streamsize(f.size()));
}

// Loads .pgm or .bmp by file extension.
inline Image load_image(const std::string& path) {
    std::string ext = path.size() >= 4 ? path.substr(path.size() - 4) : "";
    for (auto& c : ext) c = char(std::tolower(static_cast<unsigned char>(c)));
    if (ext == ".bmp") return load_bmp(path);
    if (ext == ".pgm") return load_pgm(path);
    throw std::runtime_error(path + ": use a .bmp or .pgm file");
}

// Places images side by side with a white 4-pixel gap (for before/after pictures).
inline Image side_by_side(const std::vector<const Image*>& imgs) {
    const int gap = 4;
    int w = 0, h = 0;
    for (auto* im : imgs) { w += im->w + gap; h = std::max(h, im->h); }
    Image out(w - gap, h);
    std::fill(out.px.begin(), out.px.end(), 1.0f);
    int x0 = 0;
    for (auto* im : imgs) {
        for (int y = 0; y < im->h; ++y)
            for (int x = 0; x < im->w; ++x) out.at(x0 + x, y) = im->at(x, y);
        x0 += im->w + gap;
    }
    return out;
}

// Synthetic test image: smooth gradient, sharp shapes, fine stripes and text-like detail.
// Using it means the project works without any input file.
inline Image make_test_image(int size) {
    Image img(size, size);
    const float s = float(size);
    #pragma omp parallel for collapse(2) schedule(static)
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            const float fx = x / s, fy = y / s;
            float v = 0.25f + 0.5f * fx * fy;                                   // gradient
            if ((fx - 0.3f) * (fx - 0.3f) + (fy - 0.3f) * (fy - 0.3f) < 0.04f)  // bright disk
                v = 0.9f;
            if (fx > 0.55f && fx < 0.9f && fy > 0.15f && fy < 0.45f)           // dark square
                v = 0.1f;
            if (fy > 0.6f && fy < 0.9f && fx > 0.1f && fx < 0.45f)             // stripes
                v = (int(x / (s / 64.0f)) % 2) ? 0.8f : 0.2f;
            if (fy > 0.6f && fy < 0.9f && fx > 0.55f && fx < 0.9f)             // checkerboard
                v = ((int(x / (s / 32.0f)) + int(y / (s / 32.0f))) % 2) ? 0.7f : 0.3f;
            const float cx = fx - 0.5f, cy = fy - 0.5f;                         // thin ring
            const float r = std::sqrt(cx * cx + cy * cy);
            if (std::fabs(r - 0.48f) < 0.006f) v = 1.0f;
            img.at(x, y) = v;
        }
    }
    return img;
}
