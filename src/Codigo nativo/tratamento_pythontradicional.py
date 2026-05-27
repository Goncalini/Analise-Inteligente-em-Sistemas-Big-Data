import sklearn as skl
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import preprocessing

import time
import psutil

start_time = time.time()
cpu_start = psutil.cpu_percent(interval=1)
memory_start = psutil.virtual_memory().used / (1024 ** 2)

# Dataset - Air Quality
air_quality = pd.read_csv("./../../datasets/Air_Quality.csv")

print(air_quality.head())
print(air_quality.tail())
air_quality.info()

print(air_quality.isna().sum())
print(air_quality.duplicated().sum())

# Eliminar coluna "Message"
air_quality.drop(["Message"], axis=1, inplace=True)
air_quality.info()

air_quality[air_quality.isnull().any(axis=1)]

air_quality[(air_quality['Name'] == 'Asthma emergency departments visits due to Ozone') & 
            (air_quality['Geo Type Name'] == 'Borough') & 
            (air_quality['Time Period'] == '2017-2019')]

# Eliminar linhas com valores nulos
air_quality.dropna(inplace=True)
air_quality.info()

# Eliminar Geo Type Name == 'CD' e 'UHF42'
air_quality = air_quality[~air_quality['Geo Type Name'].isin(['CD', 'UHF42'])]
air_quality.info()

# Renomear coluna corretamente
air_quality.rename(columns={"Geo Place Name": "City"}, inplace=True)
air_quality['Name'].value_counts()

air_quality['Year'] = air_quality['Start Date'].str[-4:].astype('int64')

air_quality.columns.tolist()

air_quality.drop(['Unique ID'], axis=1,inplace = True)



#  Concentration of Sulfur Dioxide (SO2)

so2_data = pd.read_csv("datasets/NYC EH Data Portal - Sulfur dioxide (SO2).csv")

so2_data.head()

so2_data.info()

so2_data['Indicator ID'] = 376
so2_data['Indicator Name'] = 'Sulfur Dioxide (SO2)'
so2_data['Measure'] = 'Mean'
so2_data['Measure Info'] = 'ppb'
so2_data['Geo Type Name'] = so2_data['GeoTypeDesc']
so2_data['Geo Join ID'] = so2_data['GeoID']
so2_data['City'] = so2_data['Geography']
so2_data['Time Period'] = ('Winter ' + (so2_data['TimePeriod'] - 1).astype(str) + '-' + so2_data['TimePeriod'].astype(str).str[-2:])
so2_data['Start Date'] = '12/01/' + so2_data['TimePeriod'].astype(str)
so2_data['Indicator Value'] = so2_data['Winter mean ppb']
so2_data['Year'] = so2_data['TimePeriod']


so2_conc = so2_data[
    ['Indicator ID', 'Indicator Name', 'Measure', 'Measure Info',
     'Geo Type Name', 'Geo Join ID', 'City', 'Time Period', 'Start Date',
     'Indicator Value', 'Year']
]

so2_conc.info()

so2_conc.tail()

so2_conc['Geo Type Name'] = so2_conc['Geo Type Name'].str.replace("UHF 34", "UHF34")

air_quality_combined = pd.concat([air_quality, so2_conc], ignore_index= True)

air_quality_combined.info()

# Dataset - Air Quality in USA during Covid-19
covid_air_quality = pd.read_csv("./../../datasets/USA.csv")

print(covid_air_quality.head())
print(covid_air_quality.tail())
covid_air_quality.info()
print(covid_air_quality.isna().sum())

nyc_boroughs = ['Bronx', 'Brooklyn', 'Queens', 'Manhattan', 'Staten Island']
covid_nyc_data = covid_air_quality[covid_air_quality['City'].isin(nyc_boroughs)]
covid_nyc_data.info()

covid_nyc_data.drop(['Country'], axis=1, inplace=True)

print(covid_nyc_data.head())
print(covid_nyc_data.tail())
print(covid_nyc_data['Date'].value_counts())

# Dataset - Adults with Asthma
asthma_adults = pd.read_csv("./../../datasets/NYC EH Data Portal - Adults with asthma (past 12 months) (filtered).csv")

print(asthma_adults.head())
print(asthma_adults.tail())
asthma_adults.info()
print(asthma_adults.isna().sum())

#asthma_adults = asthma_adults[asthma_adults['GeoTypeDesc'] == 'Borough']
asthma_adults.drop('GeoRank', axis=1, inplace=True)

asthma_adults["Adults With Asthma"] = pd.to_numeric(
    asthma_adults["Number"]
    .str.replace("*", "", regex=False)
    .str.replace(",", "")
    .str.strip(),
    errors="coerce"
)

asthma_adults[asthma_adults["Adults With Asthma"].isna()]
asthma_adults.info()
print(asthma_adults.head())
print(asthma_adults.tail())

asthma_adults["Number"] = asthma_adults.pop("Adults With Asthma")

asthma_adults.rename(columns={"GeoTypeDesc": "Geo Type Name", "GeoID": "Geo Join ID", "Geography":"City", "TimePeriod":"Year", "Number": "Adults With Asthma"}, inplace = True)

# Dataset - Mortality
mortality = pd.read_csv("./../../datasets/mortality.csv")

print(mortality.head())
print(mortality.tail())
mortality.info()
print(mortality.isna().sum())

cpu_after = psutil.cpu_percent(interval=None)
memory_after = psutil.virtual_memory().used / (1024 ** 2)
end_time = time.time()

print(f"Tempo de execução: {end_time - start_time:.2f} segundos")
print(f"Uso de CPU: {cpu_after - cpu_start:.2f} %")
print(f"Uso de memória: {memory_after - memory_start:.2f} MB")

# ===========================
# JOIN
# ===========================

print(asthma_adults.columns.tolist())

# Selecionar colunas úteis de asma
asthma_df_filtered = asthma_adults[["Year","Geo Type Name", "Geo Join ID", "City", "Adults With Asthma","Percent", "Age-adjusted percent"]]


merged_big_df = pd.merge(
    air_quality_combined,
    asthma_df_filtered,
    on=["Year","Geo Type Name", "Geo Join ID", "City"],
    how="inner"
)

merged_big_df.info()


merged_big_df.to_csv("./../../datasets/merged_big_air_quality_asthma2.csv", index=False)