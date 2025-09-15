#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier


# In[2]:


from google.colab import files
uploaded = files.upload()


# In[3]:


df = pd.read_csv("synthetic_gene_expression.csv")
df.head()


# In[4]:


X = df.drop(['Sample_ID', 'Label'], axis=1)
y = df['Label']
feature_names = X.columns.tolist()


# In[5]:


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# In[6]:


pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
explained_variance_ratio = pca.explained_variance_ratio_


# In[7]:


X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y, test_size=0.2, random_state=42
)


# In[8]:


models = {
    "Logistic Regression": LogisticRegression(),
    "Random Forest": RandomForestClassifier(),
    "SVM": SVC(),
    "KNN": KNeighborsClassifier()
}

best_model = None
best_accuracy = 0
best_model_name = ""

print("🔍 Accuracy Scores:")

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    print(f"{name}: {acc*100:.2f}%")

    if acc > best_accuracy:
        best_model = model
        best_accuracy = acc
        best_model_name = name

print(f"\n🏆 Best Model: {best_model_name} with Accuracy: {best_accuracy*100:.2f}%")


# In[9]:


from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
y_pred = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap='Blues')
plt.title("Confusion Matrix - Best Model")
plt.show()


# In[10]:


import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))
plt.plot(y_test.values, label='Actual', color='blue', linewidth=2)
plt.plot(y_pred, label='Predicted', color='red', linestyle='--', linewidth=2)

plt.title('Actual vs Predicted Values', fontsize=14)
plt.xlabel('Samples', fontsize=12)
plt.ylabel('Target Value', fontsize=12)
plt.legend()
plt.grid(True)
plt.show()


# In[11]:


import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
model_accuracies = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    model_accuracies[name] = acc
model_accuracies = dict(sorted(model_accuracies.items(), key=lambda x: x[1], reverse=True))
plt.figure(figsize=(8, 5))
plt.barh(list(model_accuracies.keys()), list(model_accuracies.values()), color='orange')
plt.xlabel("Accuracy")
plt.title("Model Comparison based on Accuracy")
plt.xlim(0, 1)
for i, v in enumerate(model_accuracies.values()):
    plt.text(v + 0.01, i, f"{v*100:.2f}%", va='center')
plt.gca().invert_yaxis()
plt.show()


# In[12]:


print("\n🧬 Enter 30 gene expression values (comma-separated):")
input_str = input()


# In[13]:


try:
    input_values = [float(x.strip()) for x in input_str.split(",")]
    if len(input_values) != 30:
        print("⚠️ Please enter exactly 30 values!")
    else:
        input_df = pd.DataFrame([input_values], columns=feature_names)
        input_scaled = scaler.transform(input_df)
        input_pca = pca.transform(input_scaled)
        prediction = best_model.predict(input_pca)
        print("🔮 Prediction for Your Input:", prediction[0])
except:
    print("❌ Invalid input. Please enter numeric values only.")


# In[ ]:


get_ipython().system('pip install shap')


# In[14]:


from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
import pandas as pd
df = pd.read_csv("synthetic_gene_expression.csv")
X = df.drop(['Sample_ID', 'Label'], axis=1)
y = df['Label']
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y, test_size=0.2, random_state=42
)
best_model = LogisticRegression()
best_model.fit(X_train, y_train)
acc = accuracy_score(y_test, best_model.predict(X_test))
print(f"✅ Logistic Regression Accuracy: {acc*100:.2f}%")


# In[15]:


get_ipython().system('pip install shap')
import shap
explainer = shap.Explainer(best_model, X_train)
shap_values = explainer(X_test)
shap.initjs()
shap.summary_plot(shap_values, X_test, feature_names=["PC1", "PC2"])
shap.waterfall_plot(shap_values[0], max_display=2)


# In[18]:


from lime.lime_tabular import LimeTabularExplainer

# Create LIME explainer
lime_explainer = LimeTabularExplainer(
    training_data=X_train,
    mode="classification",
    feature_names=["PC1", "PC2"],
    class_names=["Normal", "Tumor"],
    discretize_continuous=True
)

# Explain the first test sample
lime_exp = lime_explainer.explain_instance(
    data_row=X_test[0],
    predict_fn=best_model.predict_proba,
    num_features=2
)

# Visualize in notebook
lime_exp.show_in_notebook(show_table=True, show_all=False)

# Save to HTML file for external viewing
lime_exp.save_to_file("lime_explanation.html")
print("LIME explanation saved as lime_explanation.html")


# In[20]:


from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt
import numpy as np

# Calculate Permutation Feature Importance
pfi_results = permutation_importance(
    best_model,
    X_test,
    y_test,
    scoring='accuracy',   # or 'accuracy' for classification
    n_repeats=10,
    random_state=42
)

# Sort features by importance
sorted_idx = pfi_results.importances_mean.argsort()

# Plot PFI
plt.figure(figsize=(8, 5))
plt.barh(
    np.array(["PC1", "PC2"])[sorted_idx],  # Replace with your feature names
    pfi_results.importances_mean[sorted_idx],
    xerr=pfi_results.importances_std[sorted_idx],
    color="skyblue",
    edgecolor="black"
)
plt.xlabel("Mean Importance Score")
plt.ylabel("Features")
plt.title("Permutation Feature Importance (PFI)")
plt.tight_layout()
plt.show()


# In[ ]:


import seaborn as sns
import matplotlib.pyplot as plt
sns.set(style="whitegrid")

# === PCA scatter plot ===
pca_df = pd.DataFrame(X_pca, columns=['PC1','PC2'])
pca_df['Label'] = y.values

plt.figure(figsize=(9,6))
sns.scatterplot(
    data=pca_df, x='PC1', y='PC2',
    hue='Label', s=90, palette='Set2', edgecolor='k'
)
plt.title("PCA scatter: PC1 vs PC2 (Tumor vs Normal)")
plt.xlabel(f"PC1 ({explained_variance_ratio[0]*100:.1f}% var)")
plt.ylabel(f"PC2 ({explained_variance_ratio[1]*100:.1f}% var)")
plt.legend(title='Label')
plt.tight_layout()
plt.show()

# === Top genes by SHAP contribution for one sample ===
# Assuming gene_shap_series is available from previous SHAP analysis
# If not, this section will cause an error and needs the SHAP analysis to be run first
try:
    top_genes = gene_shap_series.abs().sort_values(ascending=False).head(10)
    plt.figure(figsize=(8,6))
    sns.barplot(x=top_genes.values, y=top_genes.index, palette='coolwarm')
    plt.title("Top Gene Contributions (SHAP) — Selected Sample")
    plt.xlabel("Absolute SHAP Value")
    plt.tight_layout()
    plt.show()
except NameError:
    print("\n⚠️ SHAP analysis has not been performed yet. Please run the SHAP analysis cells first to see the gene contribution plots.")


# === Top genes by mean absolute SHAP across multiple samples ===
# Assuming mean_abs_gene_shap_series is available from previous SHAP analysis
# If not, this section will cause an error and needs the SHAP analysis to be run first
try:
    top_mean_genes = mean_abs_gene_shap_series.sort_values(ascending=False).head(10)
    plt.figure(figsize=(8,6))
    sns.barplot(x=top_mean_genes.values, y=top_mean_genes.index, palette='magma')
    plt.title("Top Genes by Mean |SHAP| Across Test Samples")
    plt.xlabel("Mean |SHAP|")
    plt.tight_layout()
    plt.show()
except NameError:
     print("\n⚠️ SHAP analysis has not been performed yet. Please run the SHAP analysis cells first to see the mean SHAP gene contribution plots.")

