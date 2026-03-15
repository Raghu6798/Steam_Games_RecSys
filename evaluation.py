import os
import sys
from pyspark.sql import SparkSession
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.recommendation import ALSModel

# Windows hacks if needed
if os.name == 'nt':
    os.environ["JAVA_HOME"] = r"C:\Program Files\Java\jdk-17"
    os.environ["HADOOP_HOME"] = r"C:\hadoop"

spark = SparkSession.builder.appName("RecSysEvaluation").getOrCreate()

# 1. Load the Model and the Golden Dataset
print("Loading model and test data...")
model = ALSModel.load("models/als_game_model")
test_data = spark.read.parquet("data/processed/golden_dataset.parquet")

# 2. Generate Predictions
# We map 'is_recommended' to 1.0/0.0 for comparison
from pyspark.sql.functions import col, when
test_data = test_data.select(
    col("user_id"), 
    col("app_id"), 
    when(col("is_recommended") == True, 1.0).otherwise(0.0).alias("rating")
)

predictions = model.transform(test_data)

# 3. Calculate RMSE
evaluator = RegressionEvaluator(metricName="rmse", labelCol="rating", predictionCol="prediction")
rmse = evaluator.evaluate(predictions)

print(f"==============================")
print(f"Root-Mean-Square Error (RMSE) = {rmse:.4f}")
print(f"==============================")

spark.stop()
