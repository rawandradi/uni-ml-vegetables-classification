# 🥦🥕 Vegetable Image Classification – AI Course Project

## 📌 Overview
This project was developed as part of the **Artificial Intelligence (ENCS3340)** course at **Al-Quds University – Faculty of Engineering and Technology**.  

It presents a **comparative study of three machine learning models** for **image classification** using a vegetable dataset (Carrot, Cucumber, Potato, Tomato, Broccoli).  
The models evaluated are:
- **Naive Bayes Classifier**
- **Decision Tree Classifier**
- **Multi-Layer Perceptron (MLP) Neural Network**

The goal was to compare their accuracy, strengths, and limitations in classifying vegetable images.


---

## 📊 Dataset
- **Source:** [Vegetable Image Dataset – Kaggle](https://www.kaggle.com/datasets/misrakahmed/vegetable-image-dataset)  
- **Classes (5):** Carrot 🥕, Cucumber 🥒, Potato 🥔, Tomato 🍅, Broccoli 🥦  
- **Size:** ~5000 images (1000 per class)  
- **Preprocessing:**
  - Resized to **64×64 pixels**
  - Converted to RGB & flattened
  - Standardized pixel values
  - Split into **80/20 train-test**

---

## 🧑‍💻 Models & Results
### 1. Naive Bayes Classifier
- Accuracy: **68%**
- Strengths: Good at Carrot & Cucumber
- Weaknesses: Confused Tomato & Potato due to pixel independence assumption

### 2. Decision Tree Classifier
- Accuracy: **70%**
- Tuned depth = 15 (best balance between accuracy & overfitting)
- Strengths: Better interpretability
- Weaknesses: Struggled with Tomato & Broccoli

### 3. Multi-Layer Perceptron (MLP)
- Architecture: 2 hidden layers (128, 64 neurons), ReLU, Adam optimizer
- Accuracy: **96%**
- High precision & recall (>90%) across all classes
- Best performing model

📈 **Comparative Analysis:**  
MLP significantly outperformed simpler models because it could capture deeper non-linear patterns in the data.

---

## 📈 Performance Comparison
| Model          | Accuracy | Macro F1-Score |
|----------------|----------|----------------|
| Naive Bayes    | 0.68     | 0.67           |
| Decision Tree  | 0.70     | 0.70           |
| MLP (NeuralNet)| 0.96     | 0.96           |

---

## 🚀 How to Run
```bash
git clone https://github.com/<username>/uni-ml-vegetables-classification.git
cd uni-ml-vegetables-classification
pip install -r requirements.txt
jupyter notebook


