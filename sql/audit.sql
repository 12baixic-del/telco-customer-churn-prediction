SELECT COUNT(*) AS customers,
       SUM(LOWER(Churn) = 'yes') AS churned,
       SUM(LOWER(Churn) = 'no') AS retained,
       AVG(LOWER(Churn) = 'yes') AS churn_rate,
       AVG(tenure) AS mean_tenure,
       AVG(MonthlyCharges) AS mean_monthly,
       AVG(TotalCharges) AS mean_total
FROM cleaned_data;

SELECT Contract AS segment, COUNT(*) AS customers,
       SUM(LOWER(Churn) = 'yes') AS churned,
       AVG(LOWER(Churn) = 'yes') AS churn_rate
FROM cleaned_data GROUP BY Contract ORDER BY churn_rate DESC;

SELECT InternetService AS segment, COUNT(*) AS customers,
       SUM(LOWER(Churn) = 'yes') AS churned,
       AVG(LOWER(Churn) = 'yes') AS churn_rate
FROM cleaned_data GROUP BY InternetService ORDER BY churn_rate DESC;
