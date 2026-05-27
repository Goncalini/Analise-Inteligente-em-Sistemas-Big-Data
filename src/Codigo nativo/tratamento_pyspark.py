from pyspark.sql import SparkSession
from pyspark.sql.functions import col, sum
import time
import psutil

# Criar sessao Spark
spark = SparkSession.builder.appName("AirQualityAnalysis").getOrCreate()

start_time = time.time()
cpu_start = psutil.cpu_percent(interval=1)
memory_start = psutil.virtual_memory().used / (1024 ** 2)

# Dataset - Air Quality
air_quality = spark.read.csv("./../../datasets/Air_Quality.csv", header=True, inferSchema=True)
air_quality.show(5)
air_quality.printSchema()

# Contar valores nulos e duplicados
null_counts = air_quality.select([sum(col(c).isNull().cast("int")).alias(c) for c in air_quality.columns])
null_counts.show()

print(f"Duplicados: {air_quality.count() - air_quality.dropDuplicates().count()}")

# Eliminar coluna message
air_quality = air_quality.drop("Message")
air_quality.show(5)

# Eliminar linhas com valores nulos
air_quality = air_quality.dropna()
air_quality.show(5)

# Filtrar geo types
air_quality = air_quality.filter(~air_quality["Geo Type Name"].isin(["CD", "UHF42"]))

# Renomear coluna
air_quality = air_quality.withColumnRenamed("Geo Place Name", "City")

air_quality.groupBy("Name").count().show()

# Dataset - Air Quality in USA during Covid-19
covid_air_quality = spark.read.csv("./../../datasets/USA.csv", header=True, inferSchema=True)
covid_air_quality.show(5)
covid_air_quality.printSchema()

nyc_boroughs = ['Bronx', 'Brooklyn', 'Queens', 'Manhattan', 'Staten Island']
covid_nyc_data = covid_air_quality.filter(covid_air_quality["City"].isin(nyc_boroughs))

covid_nyc_data = covid_nyc_data.drop("Country")
covid_nyc_data.show(5)

covid_nyc_data.groupBy("Date").count().show()

# Dataset - Adults with Asthma
asthma_adults = spark.read.csv("./../../datasets/NYC EH Data Portal - Adults with asthma (past 12 months) (filtered).csv", header=True, inferSchema=True)
asthma_adults = asthma_adults.filter(asthma_adults["GeoTypeDesc"] == "Borough")
asthma_adults = asthma_adults.drop("GeoRank")
asthma_adults = asthma_adults.withColumnRenamed("GeoTypeDesc", "Geo Type Name")
asthma_adults = asthma_adults.withColumnRenamed("GeoID", "Geo Join ID")
asthma_adults = asthma_adults.withColumnRenamed("Geography", "City")
asthma_adults.show(5)

# Dataset - Mortality
mortality = spark.read.csv("./../../datasets/mortality.csv", header=True, inferSchema=True)
mortality.show(5)
mortality.printSchema()

cpu_after = psutil.cpu_percent(interval=None)
memory_after = psutil.virtual_memory().used / (1024 ** 2)
end_time = time.time()

print(f"Tempo de execucao: {end_time-start_time:.2f} segundos")
print(f"Uso de CPU: {cpu_after-cpu_start:.2f}%")
print(f"Uso de memoria: {memory_after-memory_start:.2f} MB")

spark.stop()