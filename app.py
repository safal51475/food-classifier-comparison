import torch, torch.nn as nn
from torchvision import transforms, models
import gradio as gr

CLASSES = ["pizza", "sushi", "ramen", "samosa", "hamburger",
           "french_fries", "ice_cream", "pancakes", "tacos", "donuts"]
# Keep this order identical to the training script

mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
tf = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(), transforms.Normalize(mean, std)])

def build(name):
    n = len(CLASSES)
    if name == "resnet18":
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, n)
    elif name == "mobilenet_v3":
        m = models.mobilenet_v3_small(weights=None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, n)
    else:
        m = models.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n)
    m.load_state_dict(torch.load(f"{name}.pth", map_location="cpu"))
    return m.eval()

MODELS = {n: build(n) for n in ["resnet18", "mobilenet_v3", "efficientnet_b0"]}

def predict(img, model_name):
    if img is None:
        return {}
    x = tf(img.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(MODELS[model_name](x), dim=1)[0]
    return {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}

demo = gr.Interface(
    fn=predict,
    inputs=[gr.Image(type="pil", label="Upload a food photo"),
            gr.Dropdown(list(MODELS), value="efficientnet_b0", label="Model")],
    outputs=gr.Label(num_top_classes=3, label="Prediction"),
    title="Food Classifier: Model Comparison",
    description="10 foods: pizza, sushi, ramen, samosa, hamburger, french fries, "
                "ice cream, pancakes, tacos, donuts. Switch models to compare them.",
)

if __name__ == "__main__":
    demo.launch()