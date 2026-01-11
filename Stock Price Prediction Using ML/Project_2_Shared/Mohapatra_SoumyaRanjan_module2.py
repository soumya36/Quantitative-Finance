"""
Module 2: Machine Learning Models, Training, and Evaluation
Contains: MLModelTrainer, HyperparameterTuner, ModelEvaluator
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)
import warnings

warnings.filterwarnings('ignore')

class MLModelTrainer:
    """
    Handles training of machine learning models for stock price prediction.
    Supports Random Forest and SVM classifiers.
    """

    def __init__(self, model_type='random_forest', random_state=42):
        """
        Initialize MLModelTrainer.

        Args:
            model_type (str): Type of model - 'random_forest' or 'svm'
            random_state (int): Random seed for reproducibility
        """
        self.model_type = model_type
        self.random_state = random_state
        self.model = None
        self.is_trained = False

    def initialize_model(self, params=None):
        """
        Initialize the specified model with given parameters.

        Args:
            params (dict): Model hyperparameters

        Returns:
            model: Initialized sklearn model
        """
        if self.model_type == 'random_forest':
            if params is None:
                params = {
                    'n_estimators': 100,
                    'max_depth': 10,
                    'min_samples_split': 5,
                    'min_samples_leaf': 2,
                    'random_state': self.random_state,
                    'n_jobs': -1,
                    # handle class imbalance
                    'class_weight': 'balanced'
                }
            self.model = RandomForestClassifier(**params)

        elif self.model_type == 'svm':
            if params is None:
                params = {
                    'C': 1.0,
                    'kernel': 'rbf',
                    'gamma': 'scale',
                    'random_state': self.random_state,
                    # handle class imbalance
                    'class_weight': 'balanced'
                }
            self.model = SVC(**params, probability=True)

        else:
            raise ValueError("model_type must be 'random_forest' or 'svm'")

        return self.model

    def train(self, X_train, y_train, params=None):
        """
        Train the model on training data.

        Args:
            X_train (pd.DataFrame or np.array): Training features
            y_train (pd.Series or np.array): Training labels
            params (dict): Model hyperparameters

        Returns:
            model: Trained model
        """
        # Initialize model if not already done
        if self.model is None:
            self.initialize_model(params)

        # Convert to numpy arrays if needed
        if isinstance(X_train, pd.DataFrame):
            X_train = X_train.values
        if isinstance(y_train, pd.Series):
            y_train = y_train.values

        # Train the model
        self.model.fit(X_train, y_train)
        self.is_trained = True

        return self.model

    def predict(self, X_test):
        """
        Make predictions on test data.

        Args:
            X_test (pd.DataFrame or np.array): Test features

        Returns:
            np.array: Predicted labels
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")

        # Convert to numpy array if needed
        if isinstance(X_test, pd.DataFrame):
            X_test = X_test.values

        predictions = self.model.predict(X_test)
        return predictions

    def predict_proba(self, X_test):
        """
        Get prediction probabilities.

        Args:
            X_test (pd.DataFrame or np.array): Test features

        Returns:
            np.array: Prediction probabilities
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")

        # Convert to numpy array if needed
        if isinstance(X_test, pd.DataFrame):
            X_test = X_test.values

        probabilities = self.model.predict_proba(X_test)
        return probabilities

    def get_feature_importance(self):
        """
        Get feature importance (only for Random Forest).

        Returns:
            np.array: Feature importance values
        """
        if self.model_type != 'random_forest':
            return None

        if not self.is_trained:
            raise ValueError("Model must be trained first")

        return self.model.feature_importances_

    def save_model(self, filepath):
        """
        Save trained model to file.

        Args:
            filepath (str): Path to save the model
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")

        with open(filepath, 'wb') as f:
            pickle.dump(self.model, f)

    def load_model(self, filepath):
        """
        Load trained model from file.

        Args:
            filepath (str): Path to load the model from
        """
        with open(filepath, 'rb') as f:
            self.model = pickle.load(f)
        self.is_trained = True

class HyperparameterTuner:
    """
    Handles hyperparameter tuning using Grid Search and Cross-Validation.
    """

    def __init__(self, model_type='random_forest', cv=5, random_state=42):
        """
        Initialize HyperparameterTuner.

        Args:
            model_type (str): Type of model - 'random_forest' or 'svm'
            cv (int): Number of cross-validation folds
            random_state (int): Random seed for reproducibility
        """
        self.model_type = model_type
        self.cv = cv
        self.random_state = random_state
        self.best_params = None
        self.best_score = None
        self.grid_search = None

    def get_param_grid(self, search_type='standard'):
        """
        Get parameter grid for hyperparameter search.

        Args:
            search_type (str): 'standard' for standard grid, 'extensive' for more options

        Returns:
            dict: Parameter grid
        """
        if self.model_type == 'random_forest':
            if search_type == 'standard':
                param_grid = {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [5, 10, 15, 20],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'max_features': ['sqrt', 'log2']
                }
            else:  # extensive
                param_grid = {
                    'n_estimators': [50, 100, 150, 200, 300],
                    'max_depth': [5, 10, 15, 20, 25, None],
                    'min_samples_split': [2, 5, 10, 15],
                    'min_samples_leaf': [1, 2, 4, 6],
                    'max_features': ['sqrt', 'log2', None]
                }

        elif self.model_type == 'svm':
            if search_type == 'standard':
                param_grid = {
                    'C': [0.1, 1, 10],
                    'kernel': ['rbf', 'poly', 'sigmoid'],
                    'gamma': ['scale', 'auto', 0.001, 0.01]
                }
            else:  # extensive
                param_grid = {
                    'C': [0.01, 0.1, 1, 10, 100],
                    'kernel': ['rbf', 'poly', 'sigmoid'],
                    'gamma': ['scale', 'auto', 0.0001, 0.001, 0.01, 0.1],
                    'degree': [2, 3, 4]  # for poly kernel
                }

        else:
            raise ValueError("model_type must be 'random_forest' or 'svm'")

        return param_grid

    def tune_parameters(self, X_train, y_train, param_grid=None, scoring='accuracy', n_jobs=-1):
        """
        Perform grid search to find best hyperparameters.

        Args:
            X_train (pd.DataFrame or np.array): Training features
            y_train (pd.Series or np.array): Training labels
            param_grid (dict): Parameter grid for search
            scoring (str): Scoring metric for optimization
            n_jobs (int): Number of parallel jobs

        Returns:
            dict: Best parameters found
        """
        # Convert to numpy arrays if needed
        if isinstance(X_train, pd.DataFrame):
            X_train = X_train.values
        if isinstance(y_train, pd.Series):
            y_train = y_train.values

        # Get parameter grid if not provided
        if param_grid is None:
            param_grid = self.get_param_grid(search_type='standard')

        # Initialize base model
        if self.model_type == 'random_forest':
            base_model = RandomForestClassifier(random_state=self.random_state, n_jobs=-1)
        elif self.model_type == 'svm':
            base_model = SVC(random_state=self.random_state, probability=True)
        else:
            raise ValueError("model_type must be 'random_forest' or 'svm'")

        # Perform grid search
        self.grid_search = GridSearchCV(
            estimator=base_model,
            param_grid=param_grid,
            cv=self.cv,
            scoring=scoring,
            n_jobs=n_jobs,
            verbose=0
        )

        self.grid_search.fit(X_train, y_train)

        # Store best parameters and score
        self.best_params = self.grid_search.best_params_
        self.best_score = self.grid_search.best_score_

        return self.best_params

    def get_best_model(self):
        """
        Get the best model from grid search.

        Returns:
            model: Best trained model
        """
        if self.grid_search is None:
            raise ValueError("Must run tune_parameters first")

        return self.grid_search.best_estimator_

    def get_cv_results(self):
        """
        Get detailed cross-validation results.

        Returns:
            pd.DataFrame: CV results
        """
        if self.grid_search is None:
            raise ValueError("Must run tune_parameters first")

        cv_results = pd.DataFrame(self.grid_search.cv_results_)
        return cv_results


class ModelEvaluator:
    """
    Evaluates model performance using various metrics.
    Calculates accuracy, precision, recall, F1, ROC-AUC, etc.
    """

    def __init__(self):
        """Initialize ModelEvaluator."""
        self.metrics = {}

    def evaluate(self, y_true, y_pred, y_pred_proba=None):
        """
        Evaluate model performance with comprehensive metrics.

        Args:
            y_true (np.array): True labels
            y_pred (np.array): Predicted labels
            y_pred_proba (np.array): Prediction probabilities (optional)

        Returns:
            dict: Dictionary of evaluation metrics
        """
        # Convert to numpy arrays if needed
        if isinstance(y_true, pd.Series):
            y_true = y_true.values
        if isinstance(y_pred, pd.Series):
            y_pred = y_pred.values

        # Calculate basic metrics
        self.metrics['accuracy'] = accuracy_score(y_true, y_pred)
        self.metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
        self.metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
        self.metrics['f1_score'] = f1_score(y_true, y_pred, zero_division=0)

        # Calculate ROC-AUC if probabilities are provided
        if y_pred_proba is not None:
            try:
                # Use probability of positive class
                if len(y_pred_proba.shape) > 1:
                    y_pred_proba_pos = y_pred_proba[:, 1]
                else:
                    y_pred_proba_pos = y_pred_proba

                self.metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba_pos)
            except:
                self.metrics['roc_auc'] = None
        else:
            self.metrics['roc_auc'] = None

        # Calculate confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        self.metrics['confusion_matrix'] = cm

        # Calculate additional metrics from confusion matrix
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            self.metrics['true_positives'] = tp
            self.metrics['true_negatives'] = tn
            self.metrics['false_positives'] = fp
            self.metrics['false_negatives'] = fn

            # Specificity
            self.metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0

            # False positive rate
            self.metrics['fpr'] = fp / (fp + tn) if (fp + tn) > 0 else 0

            # False negative rate
            self.metrics['fnr'] = fn / (fn + tp) if (fn + tp) > 0 else 0

        return self.metrics

    def get_classification_report(self, y_true, y_pred, target_names=None):
        """
        Get detailed classification report.

        Args:
            y_true (np.array): True labels
            y_pred (np.array): Predicted labels
            target_names (list): Names for target classes

        Returns:
            str: Classification report
        """
        # Convert to numpy arrays if needed
        if isinstance(y_true, pd.Series):
            y_true = y_true.values
        if isinstance(y_pred, pd.Series):
            y_pred = y_pred.values

        if target_names is None:
            target_names = ['Down', 'Up']

        report = classification_report(y_true, y_pred, target_names=target_names, zero_division=0)
        return report

    def calculate_roc_curve(self, y_true, y_pred_proba):
        """
        Calculate ROC curve data.

        Args:
            y_true (np.array): True labels
            y_pred_proba (np.array): Prediction probabilities

        Returns:
            tuple: (fpr, tpr, thresholds)
        """
        # Convert to numpy arrays if needed
        if isinstance(y_true, pd.Series):
            y_true = y_true.values

        # Use probability of positive class
        if len(y_pred_proba.shape) > 1:
            y_pred_proba_pos = y_pred_proba[:, 1]
        else:
            y_pred_proba_pos = y_pred_proba

        fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba_pos)
        return fpr, tpr, thresholds

    def compare_models(self, models_metrics):
        """
        Compare multiple models based on their metrics.

        Args:
            models_metrics (dict): Dictionary of model names and their metrics

        Returns:
            pd.DataFrame: Comparison dataframe
        """
        comparison_data = []

        for model_name, metrics in models_metrics.items():
            row = {
                'Model': model_name,
                'Accuracy': metrics.get('accuracy', None),
                'Precision': metrics.get('precision', None),
                'Recall': metrics.get('recall', None),
                'F1-Score': metrics.get('f1_score', None),
                'ROC-AUC': metrics.get('roc_auc', None)
            }
            comparison_data.append(row)

        comparison_df = pd.DataFrame(comparison_data)
        return comparison_df

    def check_benchmark(self, accuracy_threshold=0.5014, precision_threshold=0.5141):
        """
        Check if model meets benchmark requirements.

        Args:
            accuracy_threshold (float): Minimum required accuracy
            precision_threshold (float): Minimum required precision

        Returns:
            dict: Dictionary with pass/fail status and values
        """
        result = {
            'accuracy': self.metrics.get('accuracy', 0),
            'precision': self.metrics.get('precision', 0),
            'accuracy_pass': self.metrics.get('accuracy', 0) >= accuracy_threshold,
            'precision_pass': self.metrics.get('precision', 0) >= precision_threshold,
            'benchmark_pass': (
                    self.metrics.get('accuracy', 0) >= accuracy_threshold and
                    self.metrics.get('precision', 0) >= precision_threshold
            )
        }
        return result

class DataSplitter:
    """
    Utility class for splitting data into training and testing sets.
    """

    def __init__(self, train_ratio=0.6):
        """
        Initialize DataSplitter.

        Args:
            train_ratio (float): Ratio of data to use for training (0.6 = 60%)
        """
        self.train_ratio = train_ratio

    def split_data(self, df, target_column='Target', date_column='Date'):
        """
        Split data into training and testing sets.
        Uses time-series split (no shuffling to maintain temporal order).

        Args:
            df (pd.DataFrame): Input dataframe with features and target
            target_column (str): Name of target column
            date_column (str): Name of date column (for reference)

        Returns:
            tuple: (X_train, X_test, y_train, y_test, train_df, test_df)
        """
        # Calculate split point
        split_idx = int(len(df) * self.train_ratio)

        # Split into train and test
        train_df = df.iloc[:split_idx].copy()
        test_df = df.iloc[split_idx:].copy()

        # Identify feature columns (exclude target and date columns)
        exclude_cols = [target_column, date_column, 'Future_Return']
        feature_cols = [col for col in df.columns if col not in exclude_cols]

        # Split features and target
        X_train = train_df[feature_cols]
        y_train = train_df[target_column]

        X_test = test_df[feature_cols]
        y_test = test_df[target_column]

        return X_train, X_test, y_train, y_test, train_df, test_df

    def get_feature_columns(self, df, target_column='Target', date_column='Date'):
        """
        Get list of feature column names.

        Args:
            df (pd.DataFrame): Input dataframe
            target_column (str): Name of target column
            date_column (str): Name of date column

        Returns:
            list: List of feature column names
        """
        exclude_cols = [target_column, date_column, 'Future_Return']
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        return feature_cols


class ModelPipeline:
    """
    Complete pipeline for training and evaluating models.
    Integrates trainer, tuner, and evaluator.
    """

    def __init__(self, model_type='random_forest', random_state=42):
        """
        Initialize ModelPipeline.

        Args:
            model_type (str): Type of model - 'random_forest' or 'svm'
            random_state (int): Random seed for reproducibility
        """
        self.model_type = model_type
        self.random_state = random_state
        self.trainer = None
        self.tuner = None
        self.evaluator = ModelEvaluator()
        self.best_params = None
        self.train_metrics = {}
        self.test_metrics = {}

    def run_pipeline(self, X_train, X_test, y_train, y_test,
                     tune_hyperparameters=True, param_grid=None):
        """
        Run complete training and evaluation pipeline.

        Args:
            X_train: Training features
            X_test: Test features
            y_train: Training labels
            y_test: Test labels
            tune_hyperparameters (bool): Whether to tune hyperparameters
            param_grid (dict): Custom parameter grid (optional)

        Returns:
            dict: Results including model, metrics, and predictions
        """
        # Step 1: Hyperparameter tuning (if requested)
        if tune_hyperparameters:
            self.tuner = HyperparameterTuner(
                model_type=self.model_type,
                cv=5,
                random_state=self.random_state
            )
            self.best_params = self.tuner.tune_parameters(
                X_train, y_train,
                param_grid=param_grid,
                scoring='accuracy'
            )

            # Initialize trainer with best parameters
            self.trainer = MLModelTrainer(
                model_type=self.model_type,
                random_state=self.random_state
            )
            self.trainer.model = self.tuner.get_best_model()
            self.trainer.is_trained = True
        else:
            # Train with default parameters
            self.trainer = MLModelTrainer(
                model_type=self.model_type,
                random_state=self.random_state
            )
            self.trainer.train(X_train, y_train, params=self.best_params)

        # Step 2: Make predictions
        # Use probabilities to allow threshold tuning
        y_train_proba = self.trainer.predict_proba(X_train)
        y_test_proba = self.trainer.predict_proba(X_test)

        # Default hard predictions (from model) for baseline
        y_train_pred = self.trainer.predict(X_train)
        y_test_pred = self.trainer.predict(X_test)

        # Threshold tuning: try thresholds from 0.3 to 0.7 to improve precision while not collapsing accuracy
        try:
            if y_train_proba is not None and hasattr(y_train_proba, 'shape') and y_train_proba.shape[1] > 1:
                probs = y_train_proba[:, 1]
                best_thresh = 0.5
                best_prec = 0
                from sklearn.metrics import precision_score, accuracy_score
                base_acc = accuracy_score(y_train, y_train_pred)
                for t in [i/100.0 for i in range(30, 71, 2)]:
                    preds_t = (probs >= t).astype(int)
                    acc_t = accuracy_score(y_train, preds_t)
                    prec_t = precision_score(y_train, preds_t, zero_division=0)
                    # prefer higher precision but keep accuracy not below baseline by more than 0.02
                    if prec_t > best_prec and acc_t >= (base_acc - 0.02):
                        best_prec = prec_t
                        best_thresh = t
                self.best_threshold = best_thresh
                # apply threshold to train/test
                y_train_pred = (y_train_proba[:, 1] >= self.best_threshold).astype(int)
                y_test_pred = (y_test_proba[:, 1] >= self.best_threshold).astype(int)
            else:
                self.best_threshold = 0.5
        except Exception:
            self.best_threshold = 0.5

        # Step 3: Evaluate on training set
        self.train_metrics = self.evaluator.evaluate(y_train, y_train_pred, y_train_proba)

        # Step 4: Evaluate on test set
        self.test_metrics = self.evaluator.evaluate(y_test, y_test_pred, y_test_proba)

        # Step 5: Check benchmark
        benchmark_result = self.evaluator.check_benchmark()

        # Compile results
        results = {
            'model': self.trainer.model,
            'best_params': self.best_params,
            'train_metrics': self.train_metrics,
            'test_metrics': self.test_metrics,
            'benchmark_result': benchmark_result,
            'y_test_pred': y_test_pred,
            'y_test_proba': y_test_proba
        }

        return results