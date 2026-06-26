import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

class DemandPredictor:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.is_trained = False

    def prepare_data(self, df):
        df['checkout_date'] = pd.to_datetime(df['checkout_date'])
        df['month'] = df['checkout_date'].dt.month
        df['day_of_week'] = df['checkout_date'].dt.dayofweek
        df['is_exam_season'] = df['month'].isin([4, 5, 11, 12]).astype(int)
        
        feature_cols = ['month', 'day_of_week', 'is_exam_season', 'past_30d_checkouts', 'course_relevance_score']
        X = df[feature_cols]
        y = df['high_demand_label']
        return X, y

    def train(self, data_path):
        df = pd.read_csv(data_path)
        X, y = self.prepare_data(df)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        X_train_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_train_scaled, y_train)
        self.is_trained = True
        return "Model trained successfully."

    def predict_demand(self, current_features):
        if not self.is_trained:
            return {"high_demand": False, "probability_score": 0.0}
        features_df = pd.DataFrame([current_features], columns=['month', 'day_of_week', 'is_exam_season', 'past_30d_checkouts', 'course_relevance_score'])
        scaled_features = self.scaler.transform(features_df)
        prediction = self.model.predict(scaled_features)[0]
        probability = self.model.predict_proba(scaled_features)[0][1]
        return {"high_demand": bool(prediction), "probability_score": round(float(probability), 2)}