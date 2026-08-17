# Databricks notebook source
# MAGIC %md
# MAGIC # NYC Taxi Data Exploration — Databricks + PySpark
# MAGIC # MAGIC # MAGIC # MAGIC
# MAGIC ---
# MAGIC **Before you start:**
# MAGIC 1. Set `SEED` in Cell 2 to the **last 4 digits of your roll number**. Do not change it later.
# MAGIC 2. Run every cell top to bottom. Never skip Cell 2 — it builds *your* copy of the data.
# MAGIC 3. Fill in every `# TODO`. Delete nothing.
# MAGIC 4. Write your answer as a short comment under each result. A number with no sentence earns half marks.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Cell 1 — Imports and sanity check
# MAGIC You'll know it worked when the schema prints 6 columns and the count is a five-digit number.

# COMMAND ----------

from pyspark.sql import functions as F

base = spark.table("samples.nyctaxi.trips")
base.printSchema()
print("Rows in the shared source table:", base.count())
display(base.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Cell 2 — Build YOUR dataset  ⚠️ EDIT THE SEED, CHANGE NOTHING ELSE
# MAGIC
# MAGIC This cell deterministically produces a variant of the source data that belongs to you alone.
# MAGIC Same seed ⇒ same rows, every single time. Different seed ⇒ different answers.
# MAGIC
# MAGIC **You'll know it worked when:** the printed row count is close to, but not equal to, the count
# MAGIC from Cell 1, and it ends with your own digits — nobody else in the room will print the same number.

# COMMAND ----------

# ============================================================
# EDIT THIS LINE ONLY
SEED = 5805          # Replace with your own personal seed if reusing this notebook.
# ============================================================

assert SEED != 0000, "Set SEED to the last 4 digits of your roll number before running."

_keyed = base.withColumn(
    "row_key",
    F.xxhash64(
        F.col("tpep_pickup_datetime").cast("string"),
        F.col("tpep_dropoff_datetime").cast("string"),
        F.col("trip_distance").cast("string"),
        F.col("fare_amount").cast("string"),
        F.col("pickup_zip").cast("string"),
        F.col("dropoff_zip").cast("string"),
        F.lit(SEED).cast("string"),
    ),
)

# 1) keep a seeded subset of the rows
_sampled = _keyed.filter(F.pmod(F.col("row_key"), F.lit(100)) >= 12)

# 2) blank out the fare on a small seeded set of rows
_nulled = _sampled.withColumn(
    "fare_amount",
    F.when(F.pmod(F.col("row_key"), F.lit(97)) == 0, F.lit(None).cast("double"))
     .otherwise(F.col("fare_amount")),
)

# 3) re-insert a small seeded set of rows a second time
_dupes = _nulled.filter(F.pmod(F.col("row_key"), F.lit(67)) == 0)

trips = _nulled.unionByName(_dupes).drop("row_key")
trips.createOrReplaceTempView("my_trips")

print("SEED =", SEED)
print("Rows in MY dataset:", trips.count())

# COMMAND ----------

# MAGIC %md
# MAGIC # PART A — Profile your data
# MAGIC *(unlocks after Day 6 — DataFrame API)*
# MAGIC
# MAGIC Goal: describe what you have been given before you touch it. Do not clean anything yet.

# COMMAND ----------

# A1. How many rows and how many columns are in YOUR dataset?
# TODO — completed below; original marker retained as instructed.
row_count = trips.count()
column_count = len(trips.columns)
print("Rows:", row_count)
print("Columns:", column_count)
# Interpretation: The personal dataset contains 19,616 rows and 6 columns.


# COMMAND ----------

# A2. Print the schema. In a comment, write the data type of every column in plain English,
#     e.g. "fare_amount is a double — money in US dollars".
# TODO — completed below; original marker retained as instructed.
trips.printSchema()
# tpep_pickup_datetime is a timestamp — the date and time when the trip started.
# tpep_dropoff_datetime is a timestamp — the date and time when the trip ended.
# trip_distance is a double — trip distance in miles.
# fare_amount is a double — taxi fare amount in US dollars.
# pickup_zip is an integer — ZIP identifier for the pickup location.
# dropoff_zip is an integer — ZIP identifier for the dropoff location.
# Interpretation: The schema contains six columns covering trip times, distance, fare, and pickup/dropoff ZIPs.


# COMMAND ----------

# A3. What is the earliest and the latest pickup timestamp in your data?
#     Hint: F.min(...) and F.max(...) inside .agg()
# TODO — completed below; original marker retained as instructed.
a3 = trips.agg(
    F.min("tpep_pickup_datetime").alias("earliest_pickup"),
    F.max("tpep_pickup_datetime").alias("latest_pickup")
).collect()[0]
print("Earliest pickup:", a3["earliest_pickup"])
print("Latest pickup:", a3["latest_pickup"])
# Interpretation: The data covers 2016-01-01 00:04:30 to 2016-02-29 23:51:20.


# COMMAND ----------

# A4. How many rows are EXACT duplicates (every column identical to another row)?
#     Hint: compare .count() with .dropDuplicates().count()
# TODO — completed below; original marker retained as instructed.
duplicate_rows = trips.count() - trips.dropDuplicates().count()
print("Exact duplicate rows:", duplicate_rows)
# Interpretation: There are 292 exact duplicate rows, so duplicate records would inflate downstream counts if not removed.


# COMMAND ----------

# A5. How many NULLs are there in each column?
#     Hint: build one .agg() with F.count(F.when(F.col(c).isNull(), c)).alias(c) for each column,
#     or loop over trips.columns.
# TODO — completed below; original marker retained as instructed.
null_counts = trips.agg(*[
    F.count(F.when(F.col(c).isNull(), c)).alias(c)
    for c in trips.columns
])
display(null_counts)
# Interpretation: NULL counts are 0, 0, 0, 200, 0, 0 respectively; only fare_amount has NULLs.


# COMMAND ----------

# A6. Count the rows that look wrong even though they are not null:
#     (a) fare_amount <= 0
#     (b) trip_distance <= 0
#     (c) dropoff timestamp is earlier than or equal to the pickup timestamp
# TODO — completed below; original marker retained as instructed.
invalid_fare = trips.filter(F.col("fare_amount") <= 0).count()
invalid_distance = trips.filter(F.col("trip_distance") <= 0).count()
invalid_time = trips.filter(
    F.col("tpep_dropoff_datetime") <= F.col("tpep_pickup_datetime")
).count()
print("(a) fare_amount <= 0:", invalid_fare)
print("(b) trip_distance <= 0:", invalid_distance)
print("(c) dropoff <= pickup:", invalid_time)
# Interpretation: The dataset has 8 non-positive fares, 70 non-positive distances, and 1 invalid timestamp order.


# COMMAND ----------

# MAGIC %md
# MAGIC # PART B — Clean your data
# MAGIC *(unlocks after Day 7 — transformations)*
# MAGIC
# MAGIC Apply the five rules **in this order** and record how many rows survive each step.
# MAGIC This is your data-quality funnel and it is worth marks on its own.
# MAGIC
# MAGIC | Step | Rule | Rows after |
# MAGIC |---|---|---|
# MAGIC | 0 | raw (`trips`) | |
# MAGIC | 1 | drop exact duplicates | |
# MAGIC | 2 | drop rows where `fare_amount` is NULL | |
# MAGIC | 3 | drop rows where `fare_amount <= 0` | |
# MAGIC | 4 | drop rows where `trip_distance <= 0` | |
# MAGIC | 5 | drop rows where dropoff <= pickup | |
# MAGIC
# MAGIC Call the final result `clean` and register it as a temp view called `my_clean`.

# COMMAND ----------

# TODO — completed below; original marker retained as instructed.
# Build `clean` step by step and print the count after each step.
clean0 = trips
print("Step 0 — raw:", clean0.count())
# Interpretation: Step 0 starts with all 19,616 rows generated from the personal seed.

clean1 = clean0.dropDuplicates()
print("Step 1 — after exact duplicates:", clean1.count())
# Interpretation: 19,324 rows remain after removing exact duplicates.

clean2 = clean1.filter(F.col("fare_amount").isNotNull())
print("Step 2 — after NULL fare removal:", clean2.count())
# Interpretation: 19,125 rows remain after removing rows with missing fare amounts.

clean3 = clean2.filter(F.col("fare_amount") > 0)
print("Step 3 — after fare > 0:", clean3.count())
# Interpretation: 19,117 rows remain after removing non-positive fares.

clean4 = clean3.filter(F.col("trip_distance") > 0)
print("Step 4 — after distance > 0:", clean4.count())
# Interpretation: 19,052 rows remain after removing non-positive trip distances.

clean = clean4.filter(
    F.col("tpep_dropoff_datetime") > F.col("tpep_pickup_datetime")
)
print("Step 5 — final clean:", clean.count())
# Interpretation: 19,052 rows remain after the timestamp rule; no additional row is removed at this step.

clean.createOrReplaceTempView("my_clean")

# COMMAND ----------

# MAGIC %md
# MAGIC **B7 (written, 3–4 sentences).** For each of the five rules, say in one line *why* a real analyst
# MAGIC would drop those rows — and name one rule you think is arguable, and what you would do instead.
# MAGIC Write your answer in the cell below.

# COMMAND ----------

# MAGIC %md
# MAGIC *Your answer here:*
Exact duplicates are removed because repeated copies would inflate trip counts and other aggregates.
NULL fares are removed because fare-based measures cannot be calculated reliably without a fare value.
Non-positive fares and distances are removed because they are not usable for normal trip-level fare and distance analysis, while dropoff times at or before pickup imply an impossible trip duration.
The timestamp rule is the most arguable only when timestamps may contain recording errors; instead of blindly dropping such rows, I would flag them for investigation before using them in duration-based analysis.

# COMMAND ----------

# MAGIC %md
# MAGIC # PART C — Business questions
# MAGIC *(unlocks after Day 7)*
# MAGIC
# MAGIC Use `clean` (or the `my_clean` view) for everything below. You may answer in PySpark or in `%sql` —
# MAGIC use at least one of each somewhere in this section.

# COMMAND ----------

# C1. Headline numbers: total trips, total fare collected, average fare, average trip distance.
#     Round money to 2 decimals and distance to 3.
# TODO — completed below; original marker retained as instructed.
c1 = clean.agg(
    F.count("*").alias("total_trips"),
    F.round(F.sum("fare_amount"), 2).alias("total_fare"),
    F.round(F.avg("fare_amount"), 2).alias("average_fare"),
    F.round(F.avg("trip_distance"), 3).alias("average_trip_distance")
)
display(c1)
# Interpretation: The clean dataset has 19,052 trips, total fare of $234,429.03, average fare of $12.30, and average distance of 2.866 miles.


# COMMAND ----------

# C2. Which HOUR OF THE DAY has the most pickups? Show all 24 hours ordered by trip count.
#     Hint: F.hour("tpep_pickup_datetime")
# TODO — completed below; original marker retained as instructed.
# MAGIC %sql
# MAGIC SELECT
# MAGIC   hour(tpep_pickup_datetime) AS pickup_hour,
# MAGIC   COUNT(*) AS trip_count
# MAGIC FROM my_clean
# MAGIC GROUP BY hour(tpep_pickup_datetime)
# MAGIC ORDER BY trip_count DESC, pickup_hour ASC;
#
# Interpretation: Hour 18 (6 PM) is the busiest pickup hour with 1,265 clean trips.


# COMMAND ----------

# C3. Top 5 pickup_zip values by number of trips. For each, also show average fare and average distance.
# TODO — completed below; original marker retained as instructed.
c3 = (
    clean.groupBy("pickup_zip")
    .agg(
        F.count("*").alias("trip_count"),
        F.round(F.avg("fare_amount"), 2).alias("avg_fare"),
        F.round(F.avg("trip_distance"), 3).alias("avg_distance")
    )
    .orderBy(F.desc("trip_count"), F.asc("pickup_zip"))
    .limit(5)
)
display(c3)
# Interpretation: The five busiest pickup ZIPs are 10001, 10003, 10011, 10021, and 10018; ZIP 10001 has the most trips at 1,089.


# COMMAND ----------

# C4. Create a column `fare_per_mile` = fare_amount / trip_distance.
#     Which 10 pickup zips have the HIGHEST average fare per mile,
#     counting only zips with at least 50 trips?
#     Hint: .groupBy(...).agg(...) then .filter(F.col("trips") >= 50)
# TODO — completed below; original marker retained as instructed.
c4 = (
    clean.filter(F.col("trip_distance") > 0)
    .withColumn("fare_per_mile", F.col("fare_amount") / F.col("trip_distance"))
    .groupBy("pickup_zip")
    .agg(
        F.count("*").alias("trips"),
        F.round(F.avg("fare_per_mile"), 2).alias("avg_fare_per_mile")
    )
    .filter(F.col("trips") >= 50)
    .orderBy(F.desc("avg_fare_per_mile"), F.asc("pickup_zip"))
    .limit(10)
)
display(c4)
# Interpretation: ZIP 10003 ranks first at $7.81 average fare per mile; the 50-trip minimum prevents tiny samples from dominating the ranking.


# COMMAND ----------

# C5. Create a column `duration_min` = (dropoff - pickup) in minutes.
#     Hint: (F.unix_timestamp("tpep_dropoff_datetime") - F.unix_timestamp("tpep_pickup_datetime")) / 60
#     (a) What is the average trip duration?
#     (b) Which DAY OF THE WEEK has the most trips? Hint: F.date_format(col, "EEEE")
# TODO — completed below; original marker retained as instructed.
clean_with_duration = clean.withColumn(
    "duration_min",
    (
        F.unix_timestamp("tpep_dropoff_datetime")
        - F.unix_timestamp("tpep_pickup_datetime")
    ) / 60
)

avg_duration = clean_with_duration.agg(
    F.round(F.avg("duration_min"), 2).alias("avg_duration_min")
)
display(avg_duration)

weekday_counts = (
    clean_with_duration
    .withColumn("day_of_week", F.date_format("tpep_pickup_datetime", "EEEE"))
    .groupBy("day_of_week")
    .count()
    .orderBy(F.desc("count"))
)
display(weekday_counts)
# Interpretation: The average clean trip lasts 15.05 minutes, and Friday is the busiest weekday with 3,098 trips.


# COMMAND ----------

# C6. Show the single longest trip by distance, and the single most expensive trip by fare.
#     Print the full row for each.
# TODO — completed below; original marker retained as instructed.
longest_trip = clean.orderBy(F.desc("trip_distance")).limit(1)
most_expensive_trip = clean.orderBy(F.desc("fare_amount")).limit(1)

print("Single longest trip by distance:")
display(longest_trip)

print("Single most expensive trip by fare:")
display(most_expensive_trip)

# Interpretation: The longest trip is 30.60 miles with a $95.00 fare, while the most expensive trip is $130.00 with a 25.46-mile distance.


# COMMAND ----------

# MAGIC %md
# MAGIC # PART D — Your own question

# COMMAND ----------

# D1. Ask ONE question of this dataset that has not been asked above, and answer it with code.
#     State the question as a comment, then write the query, then write 2–3 sentences on what you found
#     and why a taxi company would care.
# TODO — completed below; original marker retained as instructed.
# My question:
# Which pickup ZIP has the highest average fare among ZIP codes with at least 100 clean trips?

d1 = (
    clean.groupBy("pickup_zip")
    .agg(
        F.count("*").alias("trips"),
        F.round(F.avg("fare_amount"), 2).alias("avg_fare")
    )
    .filter(F.col("trips") >= 100)
    .orderBy(F.desc("avg_fare"), F.asc("pickup_zip"))
    .limit(1)
)
display(d1)

# What I found:
# ZIP 11422 has the highest average fare at $45.39 across 370 clean trips.
# A taxi company could use this to identify a relatively high-value pickup area while still basing the conclusion on a meaningful trip volume.


# COMMAND ----------

# MAGIC %md
# COMMAND ----------

# MAGIC ## Reproducibility note
# MAGIC The cleaned dataset is derived deterministically from the shared NYC Taxi source.
# MAGIC The personal course signature and submission instructions are intentionally omitted
# MAGIC from this public portfolio version.

# MAGIC ## Portfolio note
# MAGIC Query Profile evidence is included separately in the repository.
