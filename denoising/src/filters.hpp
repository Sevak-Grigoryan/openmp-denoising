// filters.hpp — denoising filters, noise estimation and quality metrics
#pragma once
#include <vector>

#include "image.hpp"

enum class SortKind { Insertion, Merge, NthElement };

// Denoisers
Image gaussian_filter(const Image& in, float sigma);
Image median_filter(const Image& in, int radius, SortKind kind = SortKind::Insertion);
Image adaptive_median_filter(const Image& in, int max_radius, std::vector<double>* thread_times = nullptr);
Image bilateral_filter(const Image& in, int radius, float sigma_space, float sigma_range);
Image nlm_filter(const Image& in, int patch_radius, int search_radius, float h, float noise_sigma);

// Estimates the noise standard deviation from the image alone (no clean image needed):
// sigma = median(|HH wavelet coefficients|) / 0.6745  (Donoho's MAD estimator).
// The median is found with the parallel merge sort.
float estimate_noise_sigma(const Image& in, int sort_depth);

// Quality metrics: higher is better
double psnr(const Image& ref, const Image& test);  // in dB
double ssim(const Image& ref, const Image& test);  // 0..1, 7x7 windows
