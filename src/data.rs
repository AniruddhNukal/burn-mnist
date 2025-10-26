use burn::{
    data::{
        dataloader::batcher::Batcher,
        dataset:: vision::{MnistItem},
    },
    prelude::*,
};

// Simple batcher for MNIST items. Implements Batcher to convert MnistItem
// values into tensors suitable for training/evaluation.
#[derive(Clone, Debug, Default)]
pub struct MnistBatcher {}

// Container for a single batch of MNIST data.
// - images: (batch, 1, 28, 28) as Tensor<B, 3> (channel-first single channel)
// - targets: (batch, 1) integer tensor containing class labels
#[derive(Clone, Debug)]
pub struct MnistBatch<B: Backend> {
    pub images: Tensor<B, 3>,
    pub targets: Tensor<B, 1, Int>,
}

// Convert Vec<MnistItem> into a MnistBatch (tensors) on the requested device.
impl<B: Backend> Batcher<B, MnistItem, MnistBatch<B>> for MnistBatcher {
    fn batch(&self, items: Vec<MnistItem>, device: &B::Device) -> MnistBatch<B> {
        // Convert each item's raw image bytes into a float tensor and normalize.
        // Steps:
        // 1. Create TensorData from raw image bytes
        // 2. Convert element type to backend float
        // 3. Build a 2-D tensor (28, 28)
        // 4. Reshape to include channel dimension: (1, 28, 28)
        // 5. Normalize using standard MNIST mean/std
        let images = items
                .iter()
                .map(|item| TensorData::from(item.image).convert::<B::FloatElem>())
                .map(|data| Tensor::<B, 2>::from_data(data, device))
                .map(|tensor| tensor.reshape([1, 28, 28]))
                .map(|tensor| (( tensor / 255) - 0.1307) / 0.3081)
                .collect();
        
        // Convert labels into integer tensors. Each label becomes a (1,) int tensor.
        let targets = items
            .iter()
            .map(|item| {
                Tensor::<B, 1, Int>::from_data([(item.label as f64).elem::<B::IntElem>()], device)
            })
            .collect();

        // Concatenate along the batch dimension (dim 0).
        let images = Tensor::cat(images, 0);
        let targets = Tensor::cat(targets, 0);

        MnistBatch { images, targets }
    }
}


