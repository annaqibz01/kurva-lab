//! Pixel segmentation, regularized weight solving, and generative model coverage.

pub mod generative_model;
pub mod pixel_segmenter;
pub mod weights_finder;

pub use generative_model::{compute_polygon_pixel_area, pixel_potential_exact};
pub use pixel_segmenter::{
    PixelSegmenterParams, compute_merge_metric, init_pixel_segmentation,
    relabel_connected_components, run_over_segmentation,
};
pub use weights_finder::WeightsFinder;
