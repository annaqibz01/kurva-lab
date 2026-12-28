//! Preprocessing, edge detection, histogram peak finding, palette finding, and classifiers.

pub mod classifier;
pub mod edge_image;
pub mod palette_finder;
pub mod preprocessor;

pub use classifier::{classify_image_type_with_ext, classify_palette_mode};
pub use edge_image::{ColorHistogram, EdgeImage};
pub use palette_finder::{PaletteFinder, randomize_color};
pub use preprocessor::{apply_gaussian_5x5, flatten, is_transparent, load_from_bgra};
