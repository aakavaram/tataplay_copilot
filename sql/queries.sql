-- Q1: Revenue by plan

SELECT p.plan_name,
       SUM(r.amount_inr) AS revenue,
       AVG(r.amount_inr) AS avg_amount,
       COUNT(DISTINCT r.subscriber_id) AS subscriber_count
FROM subscribers s
INNER JOIN recharges r
ON s.subscriber_id = r.subscriber_id
INNER JOIN plans p
ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY revenue DESC;


-- Q2: Subscribers who never successfully recharged

SELECT s.subscriber_id,
       s.tenure_months
FROM subscribers s
LEFT JOIN recharges r
ON s.subscriber_id = r.subscriber_id
AND r.status = 'success'
WHERE r.recharge_id IS NULL;


-- Q3: City-wise ranking

SELECT s.subscriber_id,
       s.city,
       SUM(r.amount_inr) AS revenue,
       RANK() OVER (
           PARTITION BY s.city
           ORDER BY SUM(r.amount_inr) DESC
       ) AS city_rank,
       DENSE_RANK() OVER (
           PARTITION BY s.city
           ORDER BY SUM(r.amount_inr) DESC
       ) AS dense_rank,
       ROW_NUMBER() OVER (
           PARTITION BY s.city
           ORDER BY SUM(r.amount_inr) DESC, s.subscriber_id
       ) AS row_num
FROM subscribers s
INNER JOIN recharges r
ON s.subscriber_id = r.subscriber_id
WHERE r.status = 'success'
GROUP BY s.subscriber_id, s.city
ORDER BY s.city, row_num;


-- Q4: Running total

SELECT subscriber_id,
       recharge_id,
       recharge_date,
       amount_inr,
       SUM(amount_inr) OVER (
           ORDER BY recharge_date, recharge_id
       ) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
AND status = 'success'
ORDER BY recharge_date, recharge_id;