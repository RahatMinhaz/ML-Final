import gradio as gr
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

def train_and_save_model():
    df = pd.read_csv('vgsales.csv')
    df['Year'] = df['Year'].fillna(df['Year'].median())
    df['Publisher'] = df['Publisher'].fillna('Unknown')
    
    features = ['NA_Sales', 'EU_Sales', 'JP_Sales', 'Other_Sales']
    X = df[features]
    y = df['Global_Sales']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    with open('model.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    with open('game_data.pkl', 'wb') as f:
        pickle.dump(df, f)
    
    return model, df

def load_model():
    if os.path.exists('model.pkl') and os.path.exists('game_data.pkl'):
        with open('model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('game_data.pkl', 'rb') as f:
            game_data = pickle.load(f)
        return model, game_data
    return None, None

model, game_data = load_model()
if model is None:
    model, game_data = train_and_save_model()

def predict_sales(na_sales, eu_sales, jp_sales, other_sales):
    input_data = [[na_sales, eu_sales, jp_sales, other_sales]]
    prediction = model.predict(input_data)[0]
    
    similar = game_data[
        (game_data['NA_Sales'].between(na_sales*0.5, na_sales*1.5)) &
        (game_data['EU_Sales'].between(eu_sales*0.5, eu_sales*1.5))
    ].head(3)
    
    result = f"**Predicted Global Sales: ${prediction:.2f} million**"
    
    if len(similar) > 0:
        result += "\n\n**Similar Games:**"
        for idx, row in similar.iterrows():
            result += f"\n{row['Name']}: ${row['Global_Sales']:.1f}M"
    
    return result

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# Video Game Sales Predictor")
    
    with gr.Row():
        with gr.Column():
            na = gr.Slider(0, 50, value=5.0, label="North America Sales ($M)", step=0.1)
            eu = gr.Slider(0, 50, value=3.0, label="Europe Sales ($M)", step=0.1)
            jp = gr.Slider(0, 50, value=2.0, label="Japan Sales ($M)", step=0.1)
            other = gr.Slider(0, 50, value=1.0, label="Other Regions Sales ($M)", step=0.1)
            
            predict_btn = gr.Button("Predict", variant="primary")
        
        with gr.Column():
            output = gr.Markdown()
    
    examples = gr.Examples(
        examples=[
            [41.49, 29.02, 3.77, 8.46],
            [9.63, 5.31, 0.06, 1.38],
            [2.93, 1.58, 0.10, 0.61],
        ],
        inputs=[na, eu, jp, other],
        outputs=output,
        fn=predict_sales,
        cache_examples=False
    )
    
    predict_btn.click(fn=predict_sales, inputs=[na, eu, jp, other], outputs=output)

if __name__ == "__main__":
    demo.launch()