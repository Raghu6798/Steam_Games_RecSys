import os
import sys
import mlflow
import mlflow.spark
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator

# Platform-specific setup
if os.name == 'nt':
    os.environ["JAVA_HOME"] = r"C:\Program Files\Java\jdk-17"
    os.environ["HADOOP_HOME"] = r"C:\hadoop"
    os.environ["PYSPARK_PYTHON"] = sys.executable

def train_full_model():
    # 1. Setup Spark - using 4g to safely fit in WSL 7.5GB RAM
    builder = SparkSession.builder \
        .appName("GameRecSystem-MLflow-Full") \
        .master("local[*]") \
        .config("spark.driver.memory", "4g") \
        .config("spark.executor.memory", "2g")
    
    if os.name == 'nt':
        builder = builder.config("spark.hadoop.fs.file.impl", "org.apache.hadoop.fs.RawLocalFileSystem")
        
    spark = builder.getOrCreate()
    
    if os.name == 'nt':
         spark.sparkContext._jsc.hadoopConfiguration().set("fs.file.impl", "org.apache.hadoop.fs.RawLocalFileSystem")

    # Paths
    INPUT_PATH = "data/processed/golden_dataset.parquet"
    MODEL_PATH = "models/als_game_model"

    print(f"Loading full dataset from {INPUT_PATH}...")
    full_df = spark.read.parquet(INPUT_PATH)
    
    # 2. Data Preparation
    data = full_df.select(
        col("user_id"),
        col("app_id"),
        when(col("is_recommended") == True, 1.0).otherwise(0.0).alias("rating")
    ).dropna()

    # 3. Split data for validation (80/20)
    train, test = data.randomSplit([0.8, 0.2], seed=42)

    # 4. MLflow Tracking
    mlflow.set_experiment("Steam Recommendation System")
    
    with mlflow.start_run(run_name="Full Dataset ALS"):
        # Parameters - increase rank to 20 for better quality on large data
        params = {
            "rank": 10,
            "maxIter": 10,
            "regParam": 0.1,
            "userCol": "user_id",
            "itemCol": "app_id",
            "ratingCol": "rating"
        }
        mlflow.log_params(params)

        print("Training ALS model on full dataset (this will take a while)...")
        als = ALS(**params, coldStartStrategy="drop")
        model = als.fit(train)

        print("Evaluating model...")
        predictions = model.transform(test)
        evaluator = RegressionEvaluator(metricName="rmse", labelCol="rating", predictionCol="prediction")
        rmse = evaluator.evaluate(predictions)
        
        print(f"RMSE on Full Dataset: {rmse:.4f}")
        mlflow.log_metric("rmse", rmse)

        print(f"Logging model and saving weights to {MODEL_PATH}...")
        model.write().overwrite().save(MODEL_PATH)
        
        # Log model to MLflow (metadata only path for large models)
        mlflow.spark.log_model(model, "als-model")

    print("Success! Full training complete and logged to MLflow.")
    spark.stop()

if __name__ == "__main__":
    train_full_model()
