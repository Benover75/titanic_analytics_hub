import pandas as pd
import gradio as gr
import plotly.express as px
import joblib
from preprocess import load_and_preprocess
from predict import predict_survival
import matplotlib.pyplot as plt
from sklearn import tree
from PIL import Image
import io

# Load data and assets
df, X, y, le_sex, le_emb, le_title = load_and_preprocess()
models = joblib.load("model.pkl")
performance = joblib.load("performance.pkl")

# Use Random Forest as the primary model for visualizations
model = models["Random Forest"]
feature_importances = model.feature_importances_

# Plotly feature importance
fig_fi = px.bar(x=X.columns, y=feature_importances, title="Feature Importance")
fig_fi.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=40, b=20))
fig_fi.update_traces(marker_color='#0d9488')

# Custom survivors logic for stats
def survival_stats(gender, pclass):
    df_filtered = df.copy()
    if gender != "All":
        df_filtered = df_filtered[df_filtered['Sex']==le_sex.transform([gender])[0]]
    if pclass != "All":
        try:
            df_filtered = df_filtered[df_filtered['Pclass']==int(pclass)]
        except: pass
    
    fig = px.histogram(df_filtered, x="Age", color="Survived",
                       barmode='overlay', nbins=20, 
                       title="Survival Distribution by Age",
                       template="plotly_white",
                       color_discrete_map={0: "#ef4444", 1: "#10b981"})
    fig.update_layout(margin=dict(l=20, r=20, t=40, b=20))
    return fig

# Function to plot one decision tree
def plot_tree(index=0):
    estimator = model.estimators_[index]
    plt.figure(figsize=(10,6))
    tree.plot_tree(estimator, feature_names=X.columns,
                   class_names=['Died','Survived'],
                   filled=True, rounded=True, max_depth=3)
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150)
    plt.close()
    buf.seek(0)
    img = Image.open(buf)
    return img

# Model Comparison Chart
comp_df = pd.DataFrame(list(performance.items()), columns=['Model', 'Accuracy'])
fig_comp = px.bar(comp_df, x='Model', y='Accuracy', color='Accuracy',
                  title="Model Accuracy Comparison",
                  template="plotly_white", color_continuous_scale='Teal')

# Export logic (CSV)
def export_data():
    csv_path = "titanic_processed.csv"
    df.to_csv(csv_path, index=False)
    return csv_path

# Set a modern theme
theme = gr.themes.Soft(
    primary_hue="teal",
    secondary_hue="slate",
    neutral_hue="gray",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
)

# Gradio Dashboard
with gr.Blocks(title="Titanic Precision Analytics") as iface:
    gr.Markdown(
        """
        # 🚢 Titanic Precision Analytics Hub
        *Advanced passenger survival modeling and historical data synthesis.*
        """
    )
    
    with gr.Tabs():
        with gr.TabItem("🔮 Predict Survival"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### Passenger Profile")
                    with gr.Group():
                        with gr.Row():
                            pclass = gr.Dropdown([1, 2, 3], label="Ticket Class", value=3)
                            title = gr.Dropdown(list(le_title.classes_), label="Title", value="Mr")
                        
                        gender = gr.Radio(["male", "female"], label="Gender", value="male", type="index")
                        age = gr.Slider(0, 100, value=25, label="Age")
                        fare = gr.Number(value=32.0, label="Fare Paid")
                    
                    with gr.Group():
                        with gr.Row():
                            sibsp = gr.Number(value=0, label="Siblings/Spouses")
                            parch = gr.Number(value=0, label="Parents/Children")
                        embarked = gr.Dropdown([0, 1, 2], label="Port (0=C, 1=Q, 2=S)", value=2)
                    
                    model_select = gr.Dropdown(list(models.keys()), label="Select Model", value="Random Forest")
                    predict_btn = gr.Button("Analyze Survival Probability", variant="primary")
                
                with gr.Column(scale=1):
                    gr.Markdown("### Prediction Result")
                    prediction_output = gr.Label(label="Outcome Probability")
                    gr.Markdown(
                        """
                        > **Tip:** Adding 'Title' and 'Family Size' (SibSp + Parch) significantly increases model precision.
                        """
                    )

        with gr.TabItem("📊 Data Analysis"):
            gr.Markdown("### Journey Demographics")
            with gr.Row():
                with gr.Column():
                    gender_filter = gr.Dropdown(["All", "male", "female"], label="Filter Gender", value="All")
                with gr.Column():
                    class_filter = gr.Dropdown(["All", "1", "2", "3"], label="Filter Ticket Class", value="All")
            
            dynamic_plot = gr.Plot(value=survival_stats("All", "All"))
            
            with gr.Row():
                with gr.Column():
                    gr.Markdown("#### Feature Hub")
                    gr.Plot(fig_fi)
                with gr.Column():
                    gr.Markdown("#### Export Controls")
                    export_btn = gr.File(label="Download Processed Dataset")
                    trigger_export = gr.Button("Generate CSV Export")

        with gr.TabItem("📈 Model Comparison"):
            gr.Markdown("### Benchmarking Performance")
            with gr.Row():
                with gr.Column():
                    gr.Plot(fig_comp)
                with gr.Column():
                    gr.Markdown(
                        """
                        ### Performance Summary
                        Comparing multiple algorithms allows us to choose the most robust predictor.
                        Current metrics show **Random Forest** often captures non-linear relationships best in this dataset.
                        """
                    )
                    gr.Dataframe(comp_df)

        with gr.TabItem("🤖 Model Architecture"):
            gr.Markdown("### Random Forest Decision Flow")
            with gr.Row():
                with gr.Column():
                    tree_index = gr.Slider(0, len(model.estimators_)-1, step=1, label="Explore a specific tree")
                    tree_plot = gr.Image(label="Logic Visualization", value=plot_tree(0))

    # Event handlers
    predict_btn.click(
        fn=lambda pc, g, a, ss, p, f, e, t, ms: predict_survival(pc, g, a, ss, p, f, e, le_title.transform([t])[0], ms), 
        inputs=[pclass, gender, age, sibsp, parch, fare, embarked, title, model_select], 
        outputs=prediction_output
    )
    
    gender_filter.change(fn=survival_stats, inputs=[gender_filter, class_filter], outputs=dynamic_plot)
    class_filter.change(fn=survival_stats, inputs=[gender_filter, class_filter], outputs=dynamic_plot)
    tree_index.change(fn=plot_tree, inputs=tree_index, outputs=tree_plot)
    trigger_export.click(fn=export_data, outputs=export_btn)

if __name__ == "__main__":
    iface.launch(theme=theme)
