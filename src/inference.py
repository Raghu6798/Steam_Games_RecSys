import os
import sys
from pyspark.sql import SparkSession
from pyspark.ml.recommendation import ALSModel
from pyspark.sql.functions import col

# Platform-specific setup
if os.name == 'nt':
    os.environ["JAVA_HOME"] = r"C:\Program Files\Java\jdk-17"
    os.environ["HADOOP_HOME"] = r"C:\hadoop"
    os.environ["PYSPARK_PYTHON"] = sys.executable

class GameRecommender:
    def __init__(self, model_path="models/als_game_model", games_path="data/raw/games.csv"):
        self.spark = self._get_spark_session()
        print(f"Loading model from {model_path}...")
        self.model = ALSModel.load(model_path)
        print("Loading game titles...")
        self.games_df = self.spark.read.csv(games_path, header=True, inferSchema=True).select("app_id", "title").cache()

    def _get_spark_session(self):
        builder = SparkSession.builder \
            .appName("GameRecSystem-Inference") \
            .master("local[*]") \
            .config("spark.driver.memory", "2g")
        
        if os.name == 'nt':
            builder = builder.config("spark.hadoop.fs.file.impl", "org.apache.hadoop.fs.RawLocalFileSystem")
            
        spark = builder.getOrCreate()
        
        if os.name == 'nt':
             spark.sparkContext._jsc.hadoopConfiguration().set("fs.file.impl", "org.apache.hadoop.fs.RawLocalFileSystem")
        
        return spark

    def get_recommendations(self, user_id, num_recs=5):
        # Create a tiny DataFrame for the specific user
        user_df = self.spark.createDataFrame([(user_id,)], ["user_id"])
        
        # Generate recommendations for that single user
        recs = self.model.recommendForUserSubset(user_df, num_recs)
        
        if recs.count() == 0:
            return []

        # Explode and join with titles
        from pyspark.sql.functions import explode
        flat_recs = recs.withColumn("rec", explode("recommendations")) \
            .select(col("rec.app_id"), col("rec.rating"))
        
        final_recs = flat_recs.join(self.games_df, "app_id") \
            .select("title", "rating") \
            .orderBy(col("rating").desc()) \
            .collect()
            
        return [{"title": row.title, "score": row.rating} for row in final_recs]

    def stop(self):
        self.spark.stop()

# Helper for testing
if __name__ == "__main__":
    recommender = GameRecommender()
    print(f"Recommendations for User 2: {recommender.get_recommendations(2)}")
    recommender.stop()
