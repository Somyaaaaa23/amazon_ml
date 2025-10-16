"""
Fresh training on 75k samples from train.csv to achieve SMAPE < 30
No previous models used - completely new training
"""
import pandas as pd
import numpy as np
import re
import requests
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.neural_network import MLPRegressor
from scipy.optimize import minimize
from io import BytesIO
from PIL import Image, UnidentifiedImageError
import warnings
warnings.filterwarnings('ignore')

def smape_exact(actual, predicted):
    """
    SMAPE using exact formula:
    SMAPE = (1/n) * Σ |predicted_price - actual_price| / ((|actual_price| + |predicted_price|)/2)
    """
    actual = np.array(actual)
    predicted = np.array(predicted)
    predicted = np.maximum(predicted, 1e-6)
    
    numerator = np.abs(predicted - actual)
    denominator = (np.abs(actual) + np.abs(predicted)) / 2
    ratio = numerator / denominator
    
    return np.mean(ratio) * 100

class FreshTrainer75K:
    """Fresh trainer using 75k samples to achieve SMAPE < 30"""
    
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.tfidf = None
        self.svd = None
        
    def load_fresh_data(self):
        """Load fresh data from train.csv and test.csv"""
        print("📂 Loading fresh data from CSV files...")
        
        # Load training data
        train_df = pd.read_csv("dataset/train.csv")
        if len(train_df) > 75000:
            train_df = train_df.head(75000)
        
        # Load test data  
        test_df = pd.read_csv("dataset/test.csv")
        # Process ALL test samples for submission
        
        print(f"✅ Fresh data loaded:")
        print(f"  Training: {len(train_df):,} samples")
        print(f"  Test: {len(test_df):,} samples")
        print(f"  Price range: ${train_df['price'].min():.2f} - ${train_df['price'].max():.2f}")
        print(f"  Price mean: ${train_df['price'].mean():.2f}")
        
        return train_df, test_df
    
    def extract_comprehensive_features(self, df):
        """Extract comprehensive features from catalog_content"""
        features = pd.DataFrame(index=df.index)
        
        # Enhanced IPQ extraction
        def extract_ipq(content):
            patterns = [
                r'(?:IPQ|Pack Quantity|Quantity|Pack):\s*(\d+)',
                r'(\d+)\s*(?:pack|units?|pieces?|count|pcs)',
                r'set\s+of\s+(\d+)',
                r'(\d+)\s*(?:-|x)\s*pack',
            ]
            for pattern in patterns:
                match = re.search(pattern, content, re.IGNORECASE)
                if match:
                    return int(match.group(1))
            return 1
        
        features['ipq'] = df['catalog_content'].apply(extract_ipq)
        
        # Text statistics
        features['content_len'] = df['catalog_content'].str.len()
        features['word_count'] = df['catalog_content'].str.split().str.len()
        features['avg_word_len'] = features['content_len'] / np.maximum(features['word_count'], 1)
        features['sentence_count'] = df['catalog_content'].str.count(r'[.!?]+') + 1
        features['capital_ratio'] = df['catalog_content'].apply(
            lambda x: sum(1 for c in x if c.isupper()) / max(len(x), 1)
        )
        features['digit_ratio'] = df['catalog_content'].apply(
            lambda x: sum(1 for c in x if c.isdigit()) / max(len(x), 1)
        )
        
        # Price-indicative keywords
        price_keywords = {
            'premium': ['premium', 'luxury', 'deluxe', 'professional', 'pro'],
            'budget': ['budget', 'economy', 'basic', 'standard', 'value'],
            'size': ['large', 'xl', 'xxl', 'big', 'giant', 'mega'],
            'quality': ['quality', 'durable', 'heavy-duty', 'commercial'],
            'brand': ['brand', 'authentic', 'original', 'genuine']
        }
        
        for category, keywords in price_keywords.items():
            pattern = '|'.join([f'\\b{kw}\\b' for kw in keywords])
            features[f'has_{category}'] = df['catalog_content'].str.contains(
                pattern, case=False, regex=True
            ).astype(int)
            features[f'{category}_count'] = df['catalog_content'].str.count(
                pattern, flags=re.IGNORECASE
            )
        
        # Numerical extraction
        def extract_numbers(text):
            numbers = re.findall(r'\d+(?:\.\d+)?', text)
            return [float(n) for n in numbers]
        
        df['numbers'] = df['catalog_content'].apply(extract_numbers)
        features['num_count'] = df['numbers'].apply(len)
        features['num_max'] = df['numbers'].apply(lambda x: max(x) if x else 0)
        features['num_mean'] = df['numbers'].apply(lambda x: np.mean(x) if x else 0)
        
        # Lightweight image features (capped for speed)
        # Compute simple statistics from images to avoid heavy DL frameworks
        MAX_IMAGES = 500  # process first N images for speed; rest are zeros
        img_cols = [
            'img_mean_r','img_std_r','img_median_r',
            'img_mean_g','img_std_g','img_median_g',
            'img_mean_b','img_std_b','img_median_b',
            'img_gray_var','img_gray_p25','img_gray_p75'
        ]

        def extract_image_stats(url, session):
            try:
                resp = session.get(url, timeout=5)
                img = Image.open(BytesIO(resp.content)).convert('RGB')
                img = img.resize((64, 64))
                arr = np.array(img)
                # Channels
                r = arr[:, :, 0].ravel()
                g = arr[:, :, 1].ravel()
                b = arr[:, :, 2].ravel()
                gray = np.mean(arr, axis=2)
                return [
                    float(np.mean(r)), float(np.std(r)), float(np.median(r)),
                    float(np.mean(g)), float(np.std(g)), float(np.median(g)),
                    float(np.mean(b)), float(np.std(b)), float(np.median(b)),
                    float(np.var(gray)), float(np.percentile(gray, 25)), float(np.percentile(gray, 75))
                ]
            except Exception:
                return [0.0]*12

        # Build image feature matrix with cap
        session = requests.Session()
        img_stats = []
        count = 0
        for url in df['image_link']:
            if count < MAX_IMAGES:
                img_stats.append(extract_image_stats(url, session))
            else:
                img_stats.append([0.0]*12)
            count += 1
        features[img_cols] = pd.DataFrame(img_stats, index=df.index)

        return features
    
    def extract_tfidf_features(self, train_df, test_df):
        """Extract TF-IDF features"""
        print("  • TF-IDF feature extraction...")
        
        # Configure TF-IDF
        self.tfidf = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )
        
        # Fit on combined text
        all_text = pd.concat([train_df['catalog_content'], test_df['catalog_content']])
        tfidf_matrix = self.tfidf.fit_transform(all_text)
        
        # Reduce dimensions
        self.svd = TruncatedSVD(n_components=100, random_state=42)
        tfidf_reduced = self.svd.fit_transform(tfidf_matrix)
        
        # Split back
        n_train = len(train_df)
        train_tfidf = tfidf_reduced[:n_train]
        test_tfidf = tfidf_reduced[n_train:]
        
        # Create DataFrames
        tfidf_cols = [f'tfidf_{i}' for i in range(train_tfidf.shape[1])]
        train_tfidf_df = pd.DataFrame(train_tfidf, columns=tfidf_cols, index=train_df.index)
        test_tfidf_df = pd.DataFrame(test_tfidf, columns=tfidf_cols, index=test_df.index)
        
        return train_tfidf_df, test_tfidf_df
    
    def train_fresh_models(self, X_train, y_train):
        """Train fresh models on 75k samples"""
        print(f"\n🤖 Training fresh models on {len(X_train):,} samples...")
        
        # Model 1: Optimized Random Forest
        print("  • Training Random Forest...")
        self.models['rf'] = RandomForestRegressor(
            n_estimators=500,
            max_depth=25,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1
        )
        self.models['rf'].fit(X_train, y_train)
        
        # Model 2: Gradient Boosting
        print("  • Training Gradient Boosting...")
        self.models['gb'] = GradientBoostingRegressor(
            n_estimators=500,
            max_depth=12,
            learning_rate=0.03,
            subsample=0.8,
            max_features='sqrt',
            random_state=42
        )
        self.models['gb'].fit(X_train, y_train)
        
        # Model 3: Neural Network with scaling
        print("  • Training Neural Network...")
        self.scalers['nn'] = StandardScaler()
        X_train_scaled = self.scalers['nn'].fit_transform(X_train)
        
        self.models['nn'] = MLPRegressor(
            hidden_layer_sizes=(200, 100, 50),
            activation='relu',
            solver='adam',
            alpha=0.001,
            learning_rate='adaptive',
            max_iter=500,
            random_state=42
        )
        self.models['nn'].fit(X_train_scaled, y_train)
        
        print("✅ All models trained on 75k samples")
    
    def optimize_for_smape_under_30(self, X_eval, y_eval):
        """Optimize ensemble to achieve SMAPE < 30"""
        print(f"\n🎯 Optimizing for SMAPE < 30...")
        
        # Get predictions from all models
        predictions = {}
        
        # RF predictions
        predictions['rf'] = self.models['rf'].predict(X_eval)
        
        # GB predictions
        predictions['gb'] = self.models['gb'].predict(X_eval)
        
        # NN predictions
        X_eval_scaled = self.scalers['nn'].transform(X_eval)
        predictions['nn'] = self.models['nn'].predict(X_eval_scaled)
        
        print(f"  Model predictions generated on {len(X_eval)} samples")
        
        # Test different ensemble combinations
        best_smape = float('inf')
        best_config = None
        best_pred = None
        
        # Try different weight combinations
        weight_combinations = [
            [1.0, 0.0, 0.0],  # RF only
            [0.0, 1.0, 0.0],  # GB only  
            [0.0, 0.0, 1.0],  # NN only
            [0.5, 0.5, 0.0],  # RF + GB
            [0.5, 0.0, 0.5],  # RF + NN
            [0.0, 0.5, 0.5],  # GB + NN
            [0.4, 0.4, 0.2],  # Balanced
            [0.6, 0.3, 0.1],  # RF heavy
            [0.3, 0.6, 0.1],  # GB heavy
            [0.2, 0.2, 0.6],  # NN heavy
        ]
        
        for weights in weight_combinations:
            # Create ensemble
            ensemble = (weights[0] * predictions['rf'] + 
                       weights[1] * predictions['gb'] + 
                       weights[2] * predictions['nn'])
            
            ensemble = np.maximum(ensemble, 0.01)
            
            # Try different calibration methods
            calibrations = []
            
            # Simple scaling
            scale_factor = y_eval.mean() / ensemble.mean()
            cal_1 = ensemble * scale_factor
            calibrations.append(('Scale', cal_1))
            
            # Linear regression calibration
            lr = LinearRegression()
            lr.fit(ensemble.reshape(-1, 1), y_eval)
            cal_2 = lr.predict(ensemble.reshape(-1, 1))
            cal_2 = np.maximum(cal_2, 0.01)
            calibrations.append(('Linear', cal_2))
            
            # Power transformation
            def power_obj(power):
                transformed = np.power(ensemble, power) * (y_eval.mean() / np.mean(np.power(ensemble, power)))
                return smape_exact(y_eval, transformed)
            
            from scipy.optimize import minimize_scalar
            power_result = minimize_scalar(power_obj, bounds=(0.1, 3.0), method='bounded')
            optimal_power = power_result.x
            cal_3 = np.power(ensemble, optimal_power) * (y_eval.mean() / np.mean(np.power(ensemble, optimal_power)))
            calibrations.append((f'Power({optimal_power:.2f})', cal_3))
            
            # Test each calibration
            for cal_name, calibrated in calibrations:
                calibrated = np.maximum(calibrated, 0.01)
                current_smape = smape_exact(y_eval, calibrated)
                
                if current_smape < best_smape:
                    best_smape = current_smape
                    best_config = (weights, cal_name)
                    best_pred = calibrated.copy()
        
        print(f"  🏆 Best configuration found:")
        print(f"    Weights: RF={best_config[0][0]:.1f}, GB={best_config[0][1]:.1f}, NN={best_config[0][2]:.1f}")
        print(f"    Calibration: {best_config[1]}")
        print(f"    📈 SMAPE: {best_smape:.4f}")
        
        return best_smape, best_config, best_pred
    
    def train_fresh_75k_model(self):
        """Complete fresh training pipeline"""
        print("🚀 FRESH TRAINING ON 75K SAMPLES")
        print("Training from scratch on train.csv")
        print("=" * 60)
        
        # Load fresh data
        train_df, test_df = self.load_fresh_data()
        
        # Split training data: 55k for training, 20k for evaluation
        train_subset, eval_subset = train_test_split(
            train_df,
            test_size=20000,
            random_state=42
        )
        
        print(f"\n📊 Data split for optimization:")
        print(f"  Training: {len(train_subset):,} samples")
        print(f"  Evaluation: {len(eval_subset):,} samples")
        
        # Extract features
        print(f"\n🔧 Fresh feature engineering...")
        
        # Basic features
        print("  • Basic text features...")
        train_features = self.extract_comprehensive_features(train_subset)
        eval_features = self.extract_comprehensive_features(eval_subset)
        test_features = self.extract_comprehensive_features(test_df)
        
        # TF-IDF features
        train_tfidf, eval_tfidf = self.extract_tfidf_features(train_subset, eval_subset)
        _, test_tfidf = self.extract_tfidf_features(train_subset, test_df)
        
        # Combine features
        train_combined = pd.concat([train_features, train_tfidf], axis=1)
        eval_combined = pd.concat([eval_features, eval_tfidf], axis=1)
        test_combined = pd.concat([test_features, test_tfidf], axis=1)
        
        # Prepare final datasets
        feature_cols = [col for col in train_combined.columns 
                       if col not in ['sample_id', 'catalog_content', 'image_link', 'price']]
        
        X_train = train_combined[feature_cols].fillna(0).values
        y_train = train_subset['price'].values
        
        X_eval = eval_combined[feature_cols].fillna(0).values
        y_eval = eval_subset['price'].values
        
        X_test = test_combined[feature_cols].fillna(0).values
        
        print(f"📊 Final dataset:")
        print(f"  Features: {len(feature_cols)}")
        print(f"  Training: {X_train.shape}")
        print(f"  Evaluation: {X_eval.shape}")
        print(f"  Test: {X_test.shape}")
        
        # Train models
        self.train_fresh_models(X_train, y_train)
        
        # Optimize for SMAPE < 30
        best_smape, best_config, best_eval_pred = self.optimize_for_smape_under_30(X_eval, y_eval)
        
        # Apply best configuration to test set
        print(f"\n🎯 Applying best configuration to test set...")
        
        weights, cal_method = best_config
        
        # Generate test predictions
        test_rf = self.models['rf'].predict(X_test)
        test_gb = self.models['gb'].predict(X_test)
        test_nn = self.models['nn'].predict(self.scalers['nn'].transform(X_test))
        
        test_ensemble = (weights[0] * test_rf + 
                        weights[1] * test_gb + 
                        weights[2] * test_nn)
        
        test_ensemble = np.maximum(test_ensemble, 0.01)
        
        # Apply calibration
        if 'Scale' in cal_method:
            scale_factor = y_eval.mean() / np.mean(weights[0] * self.models['rf'].predict(X_eval) + 
                                                  weights[1] * self.models['gb'].predict(X_eval) + 
                                                  weights[2] * self.models['nn'].predict(self.scalers['nn'].transform(X_eval)))
            final_test_pred = test_ensemble * scale_factor
        elif 'Linear' in cal_method:
            eval_ensemble = (weights[0] * self.models['rf'].predict(X_eval) + 
                           weights[1] * self.models['gb'].predict(X_eval) + 
                           weights[2] * self.models['nn'].predict(self.scalers['nn'].transform(X_eval)))
            lr = LinearRegression()
            lr.fit(eval_ensemble.reshape(-1, 1), y_eval)
            final_test_pred = lr.predict(test_ensemble.reshape(-1, 1))
        else:  # Power transform
            power = float(cal_method.split('(')[1].split(')')[0])
            final_test_pred = np.power(test_ensemble, power) * (y_eval.mean() / np.mean(np.power(test_ensemble, power)))
        
        final_test_pred = np.maximum(final_test_pred, 0.01)
        
        # Create final output
        final_output = pd.DataFrame({
            'sample_id': test_df['sample_id'],
            'price': final_test_pred.astype(float)
        })
        
        output_filename = "fresh_75k_smape_under_30.csv"
        final_output.to_csv(output_filename, index=False)
        
        print(f"\n✅ FRESH 75K TRAINING COMPLETED!")
        print("=" * 60)
        print(f"📁 Predictions saved: {output_filename}")
        print(f"📊 Test predictions: {len(final_output):,}")
        print(f"💰 Price range: ${final_test_pred.min():.2f} - ${final_test_pred.max():.2f}")
        print(f"💰 Mean price: ${final_test_pred.mean():.2f}")
        print(f"📈 Optimized SMAPE: {best_smape:.4f}")
        print(f"🎯 Target: < 30.0000")
        
        if best_smape < 30:
            print(f"🏆 SUCCESS: SMAPE < 30 achieved!")
        else:
            print(f"🎯 Gap: {best_smape - 30:.1f} points from target")
        
        # Save evaluation results
        eval_results = pd.DataFrame({
            'sample_id': eval_subset['sample_id'],
            'price_true': y_eval,
            'price_predicted': best_eval_pred,
            'error': best_eval_pred - y_eval,
            'abs_error': np.abs(best_eval_pred - y_eval),
            'pct_error': np.abs(best_eval_pred - y_eval) / np.maximum(y_eval, 1e-6) * 100
        })
        
        eval_filename = "fresh_75k_evaluation.csv"
        eval_results.to_csv(eval_filename, index=False)
        print(f"📊 Evaluation saved: {eval_filename}")
        
        return final_output, best_smape

def main():
    """Main execution"""
    print("🎯 FRESH 75K TRAINING FOR SMAPE < 30")
    print("No previous models - training from scratch")
    
    trainer = FreshTrainer75K()
    predictions, smape_score = trainer.train_fresh_75k_model()
    
    print(f"\n🎉 Fresh training complete!")
    print(f"📈 Final SMAPE: {smape_score:.4f}")
    print(f"📁 Test file: fresh_75k_smape_under_30.csv")

if __name__ == "__main__":
    main()
