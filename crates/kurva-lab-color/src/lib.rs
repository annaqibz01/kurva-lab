//! Preprocessing, edge detection, histogram peak finding, palette finding, and classifiers.

pub mod classifier;
pub mod edge_image;
pub mod palette_finder;
pub mod preprocessor;

pub use classifier::{
    DetailLevel, ImageCategory, ImageClassification, classify_image_type_with_ext,
    classify_palette_mode, compute_image_features, parse_image_type_and_quality,
    parse_palette_mode,
};
pub use edge_image::{ColorHistogram, EdgeImage};
pub use palette_finder::{PaletteFinder, randomize_color};
pub use preprocessor::{
    apply_bilateral_oklab_5x5, apply_gaussian_5x5, flatten, is_transparent, load_from_bgra,
};
