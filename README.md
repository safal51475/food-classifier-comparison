# food-classifier-comparison
Comparing ResNet18, MobileNetV3 and EfficientNet-B0 on Food-101 using PyTorch transfer learning: accuracy vs size vs speed, with a Gradio demo.
# Food Classifier: Comparing 3 CNNs with Transfer Learning

Which pretrained CNN is best for a small food classifier? I compared
ResNet18, MobileNetV3-Small and EfficientNet-B0 on accuracy, model size
and inference speed.

* Live demo: * https://huggingface.co/spaces/safa1234/food-classifier

![Accuracy vs speed](chart.png)

#Results

| Model | Accuracy | Size | Speed (CPU) |

| ResNet18 | 85.2% | 44.7 MB | 15.2 ms |
| MobileNetV3-Small | 84.2% | 6.1 MB | 42.2 ms |
| EfficientNet-B0 | 86.9% | 16.1 MB | 129.1 ms |

Speed = average over 100 single-image predictions on a MacBook Air CPU.

# Key takeaways
- EfficientNet-B0 was the most accurate, but about 8x slower than ResNet18 on this CPU.
- MobileNetV3 was 7x smaller than ResNet18 with only about 1 point less accuracy.
- The smallest model was not the fastest. Fewer parameters does not guarantee
  lower latency, so always measure on your target hardware.

# Setup
- Dataset: Food-101 (Bossard et al., ETH Zurich), 10 classes:
  pizza, sushi, ramen, samosa, hamburger, french fries, ice cream,
  pancakes, tacos, donuts (7,500 train / 2,500 test images)
- Method: transfer learning with ImageNet-pretrained weights, frozen backbone,
  new classification head, 3 epochs, Adam (lr 1e-3)
- Framework: PyTorch + torchvision, demo built with Gradio

# Run it yourself
```bash
pip install -r requirements.txt
python train.py     # downloads Food-101 (~5 GB), trains, writes results.csv
python make_chart.py
python app.py       # launches the demo at http://127.0.0.1:7860
```

# Limitations
- Only 10 classes. Any other image (a salad, a cat) still gets a food label.
- Frozen backbone only. Fine-tuning all layers would likely score higher.
- Differences of about 1 point on 2,500 test images are within noise.
- Speed numbers are for a laptop CPU and may rank differently on phones or GPUs.
- Educational project, not a production system.