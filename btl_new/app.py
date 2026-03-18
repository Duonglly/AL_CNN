import os
import uuid
import json
import numpy as np
from datetime import datetime
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
from torchvision import transforms, models
from flask import Flask, render_template, request, jsonify, send_from_directory

# ── Config ────────────────────────────────────────────────────
CLASS_NAMES = ['british_shorthair', 'golden_retriever', 'husky',
               'other', 'persian_cat', 'poodle']
IMG_SIZE   = 224
CHECKPOINT = 'model/best_model.pth'
IMG_MEAN   = [0.485, 0.456, 0.406]
IMG_STD    = [0.229, 0.224, 0.225]
DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ── Model ─────────────────────────────────────────────────────
def build_model(backbone, num_classes):
    if backbone == 'efficientnet_v2_s':
        m = models.efficientnet_v2_s(weights=None)
        m.classifier = nn.Sequential(
            nn.Dropout(p=0.4, inplace=True),
            nn.Linear(m.classifier[1].in_features, num_classes))
    elif backbone == 'convnext_small':
        m = models.convnext_small(weights=None)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, num_classes)
    elif backbone == 'efficientnet_b4':
        m = models.efficientnet_b4(weights=None)
        m.classifier = nn.Sequential(
            nn.Dropout(p=0.4, inplace=True),
            nn.Linear(m.classifier[1].in_features, num_classes))
    else:
        raise ValueError(f'Backbone không hỗ trợ: {backbone}')
    return m


def get_tta_transforms():
    norm = [transforms.ToTensor(), transforms.Normalize(IMG_MEAN, IMG_STD)]
    return [
        transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE))] + norm),
        transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)),
                            transforms.RandomHorizontalFlip(p=1.0)] + norm),
        transforms.Compose([transforms.Resize((IMG_SIZE+16, IMG_SIZE+16)),
                            transforms.CenterCrop(IMG_SIZE)] + norm),
        transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)),
                            transforms.RandomRotation(degrees=(10, 10))] + norm),
        transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)),
                            transforms.RandomRotation(degrees=(-10, -10))] + norm),
        transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)),
                            transforms.GaussianBlur(kernel_size=5, sigma=1.5)] + norm),
        transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)),
                            transforms.ColorJitter(brightness=(0.5, 0.5))] + norm),
    ]


def load_model(path):
    ckpt     = torch.load(path, map_location=DEVICE, weights_only=False)
    backbone = ckpt.get('backbone', 'efficientnet_v2_s')
    classes  = ckpt.get('classes', CLASS_NAMES)
    m = build_model(backbone, len(classes))
    m.load_state_dict(ckpt['model_state'])
    print(f'✅ [{backbone}] val_acc={ckpt.get("val_acc",0)*100:.2f}%')
    return m.to(DEVICE).eval(), classes


try:
    MODEL, CLASSES = load_model(CHECKPOINT)
    TTA_TRANSFORMS = get_tta_transforms()
    print('✅ Model loaded OK')
except FileNotFoundError:
    MODEL, CLASSES, TTA_TRANSFORMS = None, CLASS_NAMES, []
    print(f'⚠️  Chưa có checkpoint tại "{CHECKPOINT}"')


# ── Inference ─────────────────────────────────────────────────
@torch.no_grad()
def predict(image_path):
    if MODEL is None:
        raise RuntimeError('Model chưa được load')
    img = Image.open(image_path).convert('RGB')
    logits_sum = torch.zeros(len(CLASSES)).to(DEVICE)
    for tf in TTA_TRANSFORMS:
        logits_sum += MODEL(tf(img).unsqueeze(0).to(DEVICE)).squeeze(0).softmax(dim=0)
    probs    = (logits_sum / len(TTA_TRANSFORMS)).cpu().numpy()
    pred_idx = int(np.argmax(probs))
    species  = CLASSES[pred_idx]
    conf     = float(probs[pred_idx]) * 100
    top3     = sorted(
        [{'name': CLASSES[i], 'prob': round(float(probs[i])*100, 2)} for i in range(len(CLASSES))],
        key=lambda x: x['prob'], reverse=True
    )[:3]
    return species, conf, top3


# ── Flask ─────────────────────────────────────────────────────
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)


@app.route('/uploads/<path:filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict_route():
    if 'image' not in request.files:
        return jsonify({'error': 'Không có file ảnh'}), 400
    file = request.files['image']
    if not file.filename:
        return jsonify({'error': 'File rỗng'}), 400
    path = os.path.join(app.config['UPLOAD_FOLDER'],
                        f"{uuid.uuid4()}{Path(file.filename).suffix}")
    file.save(path)
    try:
        species, conf, top3 = predict(path)
        return jsonify({
            'species'   : species,
            'confidence': round(conf, 2),
            'top3'      : top3,
            'img_url'   : '/uploads/' + Path(path).name,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500