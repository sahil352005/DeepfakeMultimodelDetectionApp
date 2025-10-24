# 🎭 Deepfake Multimodal Detection Application

A comprehensive deepfake detection system that combines visual and audio analysis using state-of-the-art deep learning models including EfficientNetV4, VGGish, and Transformer-based fusion mechanisms.

## 🌟 Features

- **Multimodal Analysis**: Combines visual and audio features for robust detection
- **Advanced Models**: 
  - EfficientNetV4 for visual deepfake detection
  - VGGish for audio deepfake detection
  - Transformer-based fusion for multimodal integration
- **Explainability**: 
  - GradCAM++ for visual artifact visualization
  - LIME for audio feature importance analysis
- **Multiple Interfaces**: Web application and command-line interface
- **Real-time Processing**: Fast inference with progress tracking
- **Batch Processing**: Analyze multiple videos simultaneously

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Clone or download the project
cd deepfakemultimodel

# Create virtual environment
python setup_environment.py

# Activate environment (Windows)
deepfake_env\Scripts\activate

# Activate environment (Linux/Mac)
source deepfake_env/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration

Edit `config.json` to specify model paths and settings:

```json
{
  "model_paths": {
    "visual_model": "path/to/visual_model.pth",
    "audio_model": "path/to/audio_model.pth",
    "multimodal_model": "path/to/multimodal_model.pth"
  },
  "processing": {
    "max_frames": 300,
    "frame_size": [224, 224],
    "audio_sample_rate": 16000
  },
  "device": "auto"
}
```

### 3. Usage

#### Web Application
```bash
python cli.py web
# Or directly
streamlit run main_app.py
```

#### Command Line Interface
```bash
# Analyze single video
python cli.py predict video.mp4

# Batch analyze directory
python cli.py batch /path/to/videos

# Analyze with custom settings
python cli.py predict video.mp4 --config custom_config.json --output-dir results
```

## 📁 Project Structure

```
deepfakemultimodel/
├── data_preprocessing.py      # Video and audio preprocessing
├── visual_model.py           # EfficientNetV4 visual model
├── audio_model.py           # VGGish audio model
├── transformer_fusion.py    # Multimodal fusion mechanism
├── explainability.py        # GradCAM++ and LIME implementations
├── utils.py                 # Utility functions and model management
├── main_app.py             # Streamlit web application
├── cli.py                  # Command-line interface
├── config.json             # Configuration file
├── requirements.txt        # Python dependencies
├── setup_environment.py   # Environment setup script
└── README.md              # This file
```

## 🧠 Model Architecture

### Visual Model (EfficientNetV4)
- **Backbone**: EfficientNetV4 for feature extraction
- **Temporal Modeling**: 1D convolution and attention mechanisms
- **Artifact Detection**: Specialized CNN for visual artifact detection
- **Output**: Visual features + classification logits

### Audio Model (VGGish)
- **Architecture**: VGG-like CNN adapted for audio
- **Input Processing**: Mel spectrogram and MFCC features
- **Feature Extraction**: Multi-scale audio feature extraction
- **Output**: Audio features + classification logits

### Fusion Model (Transformer)
- **Cross-modal Attention**: Attention between visual and audio features
- **Positional Encoding**: Temporal position information
- **Multi-layer Fusion**: Multiple transformer layers for deep fusion
- **Output**: Fused features + final classification

## 🔍 Explainability Features

### GradCAM++
- **Visual Heatmaps**: Shows which regions contribute to deepfake detection
- **Frame-level Analysis**: Analyzes individual video frames
- **Artifact Visualization**: Highlights potential manipulation areas

### LIME
- **Audio Feature Importance**: Identifies important audio features
- **Mel Spectrogram Analysis**: Shows frequency-time importance
- **MFCC Analysis**: Analyzes cepstral feature contributions

## 📊 Usage Examples

### Web Application
1. Launch the web app: `python cli.py web`
2. Upload a video file
3. Configure settings in the sidebar
4. Click "Analyze Video"
5. View results with interactive visualizations

### Command Line
```bash
# Basic analysis
python cli.py predict sample_video.mp4

# Advanced analysis with explanations
python cli.py predict sample_video.mp4 --output-dir detailed_results

# Batch processing
python cli.py batch ./video_dataset/ --output-dir batch_results

# Skip explanations for faster processing
python cli.py predict sample_video.mp4 --no-explanations
```

## ⚙️ Configuration Options

### Model Paths
- `visual_model`: Path to pretrained visual model
- `audio_model`: Path to pretrained audio model
- `multimodal_model`: Path to pretrained fusion model

### Processing Settings
- `max_frames`: Maximum number of frames to process (default: 300)
- `frame_size`: Frame dimensions (default: [224, 224])
- `audio_sample_rate`: Audio sampling rate (default: 16000)

### Inference Settings
- `batch_size`: Batch size for processing (default: 1)
- `generate_explanations`: Enable/disable explanation generation
- `save_explanations`: Save explanation visualizations

## 🔧 Advanced Usage

### Custom Model Training
```python
from visual_model import create_visual_model
from audio_model import create_audio_model
from transformer_fusion import create_multimodal_model

# Create models
visual_model = create_visual_model()
audio_model = create_audio_model()
multimodal_model = create_multimodal_model(visual_model, audio_model)

# Training code here...
```

### Custom Explainability
```python
from explainability import create_explainability_tools

# Create explainer
explainer = create_explainability_tools(multimodal_model)

# Generate explanations
explanations = explainer.explain_prediction(
    frames, mel_spec, mfcc, save_dir="explanations"
)
```

## 📈 Performance Considerations

### Hardware Requirements
- **GPU**: Recommended for faster processing (CUDA-compatible)
- **RAM**: Minimum 8GB, recommended 16GB+
- **Storage**: SSD recommended for large video datasets

### Optimization Tips
- Use GPU acceleration when available
- Reduce `max_frames` for faster processing
- Disable explanations for batch processing
- Use appropriate batch sizes based on GPU memory

## 🐛 Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce batch size in config
   - Use CPU processing: set `device: "cpu"`

2. **Model Loading Errors**
   - Check model file paths in config
   - Ensure model files are compatible

3. **Video Processing Errors**
   - Verify video file format support
   - Check file permissions and paths

4. **Dependency Issues**
   - Reinstall requirements: `pip install -r requirements.txt`
   - Check Python version compatibility

### Debug Mode
```bash
# Enable debug logging
export PYTHONPATH=.
python -c "import logging; logging.basicConfig(level=logging.DEBUG)"
python cli.py predict video.mp4
```

## 📚 API Reference

### Core Classes

#### `ModelManager`
- `load_model(model_type, model_path, config)`: Load models
- `save_model(model_type, save_path, additional_info)`: Save models
- `get_model(model_type)`: Get loaded model

#### `InferenceEngine`
- `predict_video(video_path, generate_explanations, save_explanations, output_dir)`: Predict deepfake

#### `VideoProcessor`
- `process_video(video_path)`: Process video file
- `_extract_frames(video_path)`: Extract video frames
- `_extract_audio(video_path)`: Extract audio

### Model Classes

#### `VisualDeepfakeDetector`
- `forward(frames)`: Forward pass
- `predict(frames)`: Get prediction
- `get_visual_features(frames)`: Get features

#### `AudioDeepfakeDetector`
- `forward(mel_spec, mfcc)`: Forward pass
- `predict(mel_spec, mfcc)`: Get prediction
- `get_audio_features(mel_spec, mfcc)`: Get features

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- EfficientNetV4 architecture
- VGGish audio model
- Transformer attention mechanisms
- GradCAM++ and LIME explainability methods
- Streamlit for web interface

## 📞 Support

For questions, issues, or contributions:
- Create an issue on GitHub
- Check the troubleshooting section
- Review the API documentation

---

**Note**: This application is for research and educational purposes. Always verify results with additional methods and consider the limitations of deepfake detection systems.
