import json
import os

notebook = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# 🎯 AI-Powered Interview Emotion Analyzer – Google Colab Runner\n",
    "\n",
    "Welcome to the Google Colab runner for the **AI-Powered Interview Emotion Analyzer**! This notebook is configured to run on Google Colab's GPU and CPU environments. It guides you through setting up the environment, training the Face Emotion CNN and Voice Emotion LSTM models, evaluating performance, running inference, and launching the interactive Streamlit dashboard.\n",
    "\n",
    "### 🚀 Enable GPU Acceleration\n",
    "Before starting, ensure that GPU acceleration is enabled for fast model training:\n",
    "1. Go to the menu: **Runtime** -> **Change runtime type**.\n",
    "2. Under **Hardware accelerator**, select **T4 GPU** (or any available GPU).\n",
    "3. Click **Save**."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 📂 Step 1: Import Project Files & Datasets\n",
    "\n",
    "To run the project on Google Colab, you need the project code and the dataset folder. Choose one of the following methods to load the files:\n",
    "\n",
    "### Method A: Mount Google Drive (Recommended)\n",
    "If you have uploaded the project folder `interview_emotion_analyzer` to your Google Drive, run the cell below to mount your drive and copy the files to the local Colab directory (local runtime copy provides much faster training speed than running directly from Drive).\n",
    "\n",
    "### Method B: Upload Project ZIP\n",
    "Alternatively, you can compress your local project folder into a `.zip` file (e.g., `interview_emotion_analyzer.zip`), upload it to the root of your Colab filesystem using the sidebar files menu, and run the unzip cell."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# @title Mount Google Drive & Copy Project\n",
    "import os, sys\n",
    "\n",
    "try:\n",
    "    from google.colab import drive\n",
    "    drive.mount('/content/drive')\n",
    "    \n",
    "    # Path to project folder in Drive (adjust if your folder is named/located differently)\n",
    "    DRIVE_PROJECT_PATH = '/content/drive/MyDrive/interview_emotion_analyzer'\n",
    "    LOCAL_PROJECT_PATH = '/content/interview_emotion_analyzer'\n",
    "\n",
    "    if os.path.exists(DRIVE_PROJECT_PATH):\n",
    "        print(\"Copying project files to local runtime (for fast I/O)...\")\n",
    "        !cp -r \"$DRIVE_PROJECT_PATH\" /content/\n",
    "        print(\"Done!\")\n",
    "        %cd \"$LOCAL_PROJECT_PATH\"\n",
    "        sys.path.append(os.getcwd())\n",
    "    else:\n",
    "        print(f\"[WARN] Drive project path '{DRIVE_PROJECT_PATH}' not found.\")\n",
    "        print(\"Please check your Drive path or use Method B (ZIP Upload) below.\")\n",
    "except Exception as e:\n",
    "    print(\"Drive mounting skipped or failed. Error:\", e)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# @title (Optional) Unzip Uploaded ZIP File\n",
    "# Run this cell ONLY if you uploaded a ZIP file instead of mounting Google Drive\n",
    "import os, sys\n",
    "\n",
    "zip_file = \"/content/interview_emotion_analyzer.zip\"\n",
    "if os.path.exists(zip_file):\n",
    "    print(\"Unzipping project files...\")\n",
    "    !unzip -q \"$zip_file\" -d /content/\n",
    "    print(\"Done unzipping!\")\n",
    "    %cd /content/interview_emotion_analyzer\n",
    "    sys.path.append(os.getcwd())\n",
    "else:\n",
    "    print(\"No ZIP file found at /content/interview_emotion_analyzer.zip. Proceeding...\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## ⚙️ Step 2: Install Requirements\n",
    "Run the cell below to install all project dependencies from `requirements.txt`."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Install requirements\n",
    "!pip install -r requirements.txt\n",
    "# Ensure soundfile and librosa are ready to handle wav files\n",
    "!apt-get install -y libsndfile1"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "Let's verify that our directory has the required dataset folders."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import os\n",
    "print(\"Current Working Directory:\", os.getcwd())\n",
    "print(\"Files in workspace:\", os.listdir('.'))\n",
    "\n",
    "dataset_dir = 'dataset'\n",
    "if os.path.exists(dataset_dir):\n",
    "    print(\"\\nDataset directories found:\")\n",
    "    for d in os.listdir(dataset_dir):\n",
    "        path = os.path.join(dataset_dir, d)\n",
    "        if os.path.isdir(path):\n",
    "            print(f\"  - {d}/ (contains {len(os.listdir(path))} items)\")\n",
    "else:\n",
    "    print(f\"\\n[ERROR] '{dataset_dir}' folder not found. Please place datasets under dataset/ folder.\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 🏋️ Step 3: Train the Models\n",
    "\n",
    "### 1. Face Emotion CNN (FER2013)\n",
    "The Face CNN is trained on the FER2013 grayscale dataset. On GPU, this takes about 3–5 minutes for 30 epochs."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "!python face_emotion/train.py"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 2. Voice Emotion LSTM (RAVDESS + CREMA-D + TESS)\n",
    "The Voice LSTM reads and extracts features from the three audio datasets automatically, saves the model, and exports the scaler pickle."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "!python voice_emotion/train.py"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 🔬 Step 4: Run Inference and Verify Code\n",
    "\n",
    "Let's test the face emotion and voice emotion predictors on sample data. We will also display sample predictions and plots."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import sys, os\n",
    "sys.path.append(os.getcwd())\n",
    "\n",
    "import cv2\n",
    "import matplotlib.pyplot as plt\n",
    "from face_emotion.predict import FaceEmotionPredictor\n",
    "from utils.config import FACE_MODEL_PATH, FER_TEST_DIR\n",
    "\n",
    "if os.path.exists(FACE_MODEL_PATH):\n",
    "    predictor = FaceEmotionPredictor()\n",
    "    \n",
    "    # Find a sample image from the test set\n",
    "    sample_class = 'happy'\n",
    "    class_dir = os.path.join(FER_TEST_DIR, sample_class)\n",
    "    if os.path.exists(class_dir) and os.listdir(class_dir):\n",
    "        img_name = os.listdir(class_dir)[0]\n",
    "        img_path = os.path.join(class_dir, img_name)\n",
    "        \n",
    "        # Run prediction\n",
    "        img = cv2.imread(img_path)\n",
    "        annotated, results = predictor.annotate_frame(img)\n",
    "        \n",
    "        # Plot result\n",
    "        fig, axes = plt.subplots(1, 2, figsize=(10, 4))\n",
    "        axes[0].imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))\n",
    "        axes[0].set_title(\"Prediction Annotation\")\n",
    "        axes[0].axis('off')\n",
    "        \n",
    "        if results:\n",
    "            r = results[0]\n",
    "            probs = r[\"probabilities\"]\n",
    "            axes[1].barh(list(probs.keys()), [v * 100 for v in probs.values()], color='teal')\n",
    "            axes[1].set_xlim(0, 100)\n",
    "            axes[1].set_xlabel(\"Confidence %\")\n",
    "            axes[1].set_title(f\"Predicted: {r['emotion']} ({r['confidence']*100:.1f}%)\")\n",
    "        plt.tight_layout()\n",
    "        plt.show()\n",
    "    else:\n",
    "        print(\"No test images found to run face inference test.\")\n",
    "else:\n",
    "    print(\"Face model not trained yet. Please train it first.\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import sys, os\n",
    "sys.path.append(os.getcwd())\n",
    "\n",
    "import matplotlib.pyplot as plt\n",
    "from voice_emotion.predict import VoiceEmotionPredictor\n",
    "from utils.config import VOICE_MODEL_PATH, RAVDESS_DIR\n",
    "\n",
    "if os.path.exists(VOICE_MODEL_PATH):\n",
    "    predictor = VoiceEmotionPredictor()\n",
    "    \n",
    "    # Find sample audio\n",
    "    actor_dir = os.path.join(RAVDESS_DIR, 'Actor_01')\n",
    "    if os.path.exists(actor_dir) and os.listdir(actor_dir):\n",
    "        wav_name = os.listdir(actor_dir)[0]\n",
    "        wav_path = os.path.join(actor_dir, wav_name)\n",
    "        \n",
    "        # Run prediction\n",
    "        result = predictor.predict_file(wav_path)\n",
    "        print(\"Voice Prediction Result:\", result)\n",
    "        \n",
    "        # Play audio in notebook\n",
    "        import IPython.display as ipd\n",
    "        display(ipd.Audio(wav_path))\n",
    "        \n",
    "        # Plot probabilities\n",
    "        probs = result[\"probabilities\"]\n",
    "        plt.figure(figsize=(8, 3))\n",
    "        plt.bar(probs.keys(), [v * 100 for v in probs.values()], color='coral')\n",
    "        plt.ylabel(\"Confidence %\")\n",
    "        plt.title(f\"Voice Emotion Probabilities - Predicted: {result['emotion']}\")\n",
    "        plt.ylim(0, 100)\n",
    "        plt.show()\n",
    "    else:\n",
    "        print(\"No voice files found to run voice inference test.\")\n",
    "else:\n",
    "    print(\"Voice model not trained yet. Please train it first.\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 📸 Web Browser Camera Test (Colab Specific)\n",
    "Since Google Colab runs on a remote server, standard OpenCV camera windows cannot open. However, we can use a custom Javascript helper to capture a photo from your browser's webcam and detect face emotions in real-time."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# @title Live Webcam Capture snippet\n",
    "import sys, os\n",
    "sys.path.append(os.getcwd())\n",
    "\n",
    "from IPython.display import display, Javascript\n",
    "from google.colab.output import eval_js\n",
    "from PIL import Image\n",
    "import io\n",
    "import cv2\n",
    "import numpy as np\n",
    "from base64 import b64decode\n",
    "import matplotlib.pyplot as plt\n",
    "\n",
    "def take_photo(filename='photo.jpg', quality=0.8):\n",
    "  js = Javascript('''\n",
    "    async function takePhoto(quality) {\n",
    "      const div = document.createElement('div');\n",
    "      const capture = document.createElement('button');\n",
    "      capture.textContent = 'Capture Photo';\n",
    "      div.appendChild(capture);\n",
    "\n",
    "      const video = document.createElement('video');\n",
    "      video.style.display = 'block';\n",
    "      const stream = await navigator.mediaDevices.getUserMedia({video: true});\n",
    "\n",
    "      document.body.appendChild(div);\n",
    "      div.appendChild(video);\n",
    "      video.srcObject = stream;\n",
    "      await video.play();\n",
    "\n",
    "      // Resize the output to fit the video element.\n",
    "      google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true);\n",
    "\n",
    "      // Wait for Capture to be clicked.\n",
    "      await new Promise((resolve) => capture.onclick = resolve);\n",
    "\n",
    "      const canvas = document.createElement('canvas');\n",
    "      canvas.width = video.videoWidth;\n",
    "      canvas.height = video.videoHeight;\n",
    "      canvas.getContext('2d').drawImage(video, 0, 0);\n",
    "      stream.getVideoTracks()[0].stop();\n",
    "      div.remove();\n",
    "      return canvas.toDataURL('image/jpeg', quality);\n",
    "    }\n",
    "    ''')\n",
    "  display(js)\n",
    "  data = eval_js('takePhoto({})'.format(quality))\n",
    "  binary = b64decode(data.split(',')[1])\n",
    "  with open(filename, 'wb') as f:\n",
    "    f.write(binary)\n",
    "  return filename\n",
    "\n",
    "try:\n",
    "  filename = take_photo()\n",
    "  print('Saved to {}'.format(filename))\n",
    "  \n",
    "  # Run face emotion analyzer\n",
    "  from face_emotion.predict import FaceEmotionPredictor\n",
    "  predictor = FaceEmotionPredictor()\n",
    "  img = cv2.imread(filename)\n",
    "  annotated, results = predictor.annotate_frame(img)\n",
    "  \n",
    "  # Show result\n",
    "  plt.figure(figsize=(8, 6))\n",
    "  plt.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))\n",
    "  plt.axis('off')\n",
    "  plt.title(\"Face Emotion Detected\")\n",
    "  plt.show()\n",
    "  \n",
    "  if results:\n",
    "      print(\"Predictions:\")\n",
    "      for r in results:\n",
    "          print(f\"  - {r['emotion'].upper()} with confidence {r['confidence']*100:.1f}%\")\n",
    "  else:\n",
    "      print(\"No face detected in the photo.\")\n",
    "\n",
    "except Exception as err:\n",
    "  print(str(err))"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 🖥️ Step 5: Launch Streamlit Dashboard via localtunnel\n",
    "\n",
    "Google Colab allows you to run Streamlit apps by running them in the background and using a tunneling service like `localtunnel` to forward port 8501 to a public website.\n",
    "\n",
    "### 🔑 Security Notice\n",
    "Localtunnel now requires entering your **public endpoint IP address** (the external IP of the Colab virtual machine) to view the site. \n",
    "- We print this IP address below.\n",
    "- Copy it, click the tunnel link, paste the IP address in the prompt, and click **Submit**."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# @title Launch Dashboard\n",
    "import urllib.request\n",
    "import os\n",
    "\n",
    "# 1. Fetch the Colab external IP address (you will need to paste this in localtunnel screen)\n",
    "colab_ip = urllib.request.urlopen('https://ipv4.icanhazip.com').read().decode('utf8').strip()\n",
    "print(\"=\" * 60)\n",
    "print(f\"STEP A: COPY THIS IP ADDRESS:  {colab_ip}\")\n",
    "print(\"=\" * 60)\n",
    "\n",
    "# 2. Install localtunnel\n",
    "print(\"\\nInstalling localtunnel npm package...\")\n",
    "!npm install -g localtunnel &>/dev/null\n",
    "print(\"Localtunnel installed successfully.\")\n",
    "\n",
    "# 3. Start Streamlit in background\n",
    "print(\"\\nStarting Streamlit in the background...\")\n",
    "!streamlit run app/dashboard.py &>/content/streamlit_logs.txt &\n",
    "\n",
    "print(\"Streamlit started. Exposing port 8501 via localtunnel...\")\n",
    "print(\"STEP B: CLICK THE LINK BELOW AND PASTE THE IP ADDRESS ABOVE TO ACCESS YOUR STREAMLIT APP:\")\n",
    "\n",
    "# 4. Start localtunnel\n",
    "!npx localtunnel --port 8501"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python",
   "version": "3.10.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 2
}

output_path = os.path.abspath(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'interview_emotion_analyzer_colab.ipynb'))

with open(output_path, 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

print(f"Notebook generated successfully at {output_path}")
