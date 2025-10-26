mod data;
mod model;
mod training;

use crate::model::{ModelConfig};
use crate::training::TrainingConfig;

use burn::backend::Autodiff;
use burn::optim::AdamConfig;
use burn::backend::ndarray::NdArray;
fn main() {
    type MyBackend = NdArray<f32>;
    type MyAutodiffBackend = Autodiff<MyBackend>;

    let device = burn::backend::ndarray::NdArrayDevice::default();
    let artifact_dir = "./artifacts";
    crate::training::train::<MyAutodiffBackend> (
        artifact_dir,
        TrainingConfig::new(
            ModelConfig::new(10, 512),
            AdamConfig::new()
        ),
        device.clone(),
    );
}

