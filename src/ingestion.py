import os
import sys
from pyspark.sql.types import StructType, StructField, IntegerType, StringType, BooleanType, DoubleType

# Spark environment setup
if os.name == 'nt':
    os.environ["JAVA_HOME"] = r"C:\Program Files\Java\jdk-17"
    os.environ["HADOOP_HOME"] = r"C:\hadoop"
    os.environ["PYSPARK_PYTHON"] = sys.executable

from pyspark.sql import SparkSession


def ingest_data():
    # Reduced memory to 4g to fit within WSL's 7.5GB limit
    builder = SparkSession.builder \
        .appName("SteamIngestionPipeline-Full") \
        .master("local[*]") \
        .config("spark.driver.memory", "4g") \
        .config("spark.executor.memory", "2g") \
        .config("spark.sql.parquet.compression.codec", "snappy")
    
    if os.name == 'nt':
        builder = builder.config("spark.hadoop.fs.file.impl", "org.apache.hadoop.fs.RawLocalFileSystem")
        
    spark = builder.getOrCreate()

    if os.name == 'nt':
         spark.sparkContext._jsc.hadoopConfiguration().set("fs.file.impl", "org.apache.hadoop.fs.RawLocalFileSystem")

    # Use relative paths
    recs_path = "data/raw/recommendations.csv"
    output_path = "data/processed/golden_dataset.parquet"

    # Define Schema manualy for the 2GB recommendations.csv
    recs_schema = StructType([
        StructField("app_id", IntegerType(), True),
        StructField("helpful", IntegerType(), True),
        StructField("funny", IntegerType(), True),
        StructField("date", StringType(), True),
        StructField("is_recommended", BooleanType(), True),
        StructField("hours", DoubleType(), True),
        StructField("user_id", IntegerType(), True),
        StructField("review_id", IntegerType(), True)
    ])

    print(f"Reading full recommendations from: {recs_path}...")
    recs = spark.read.csv(recs_path, header=True, schema=recs_schema)
    
    print(f"Saving to {output_path} (Pure format conversion to save RAM)...")
    # We skip the join here to minimize memory pressure during the heavy write
    recs.write.mode("overwrite").parquet(output_path)
    
    print("Ingestion complete! Golden dataset (recommendations only) created.")
    spark.stop()

if __name__ == "__main__":
    ingest_data()