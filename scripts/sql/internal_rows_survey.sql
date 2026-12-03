-- Read-only survey: open executions for agent_type 'internal'
-- (agent_name task-manager / bash-executor) that never reach a terminal status.
-- Non-terminal status is 'running' (ExecutionStatus.RUNNING in models/session_models.py).
-- Every statement is a SELECT inside a READ ONLY transaction that is rolled back.
\pset pager off

BEGIN READ ONLY;

\echo '== 1. all internal rows by agent_name, agent_type, status =='
SELECT agent_name, agent_type, status, count(*) AS n
FROM agent_executions
WHERE agent_name IN ('task-manager', 'bash-executor') OR agent_type = 'internal'
GROUP BY agent_name, agent_type, status
ORDER BY n DESC;

\echo '== 2. RUNNING internal rows: start range and age buckets =='
SELECT min(started_at) AS first_started,
       max(started_at) AS last_started,
       count(*) FILTER (WHERE now() - started_at < interval '24 hours') AS under_24h,
       count(*) FILTER (WHERE now() - started_at >= interval '24 hours'
                          AND now() - started_at < interval '7 days') AS d1_to_d7,
       count(*) FILTER (WHERE now() - started_at >= interval '7 days'
                          AND now() - started_at < interval '30 days') AS d7_to_d30,
       count(*) FILTER (WHERE now() - started_at >= interval '30 days') AS over_30d,
       count(*) AS total_running
FROM agent_executions
WHERE (agent_name IN ('task-manager', 'bash-executor') OR agent_type = 'internal')
  AND status = 'running';

\echo '== 3. RUNNING internal rows by owning session status =='
SELECT s.status AS session_status,
       count(*) AS n_executions,
       count(DISTINCT ae.session_id) AS n_sessions
FROM agent_executions ae
LEFT JOIN sessions s ON s.id = ae.session_id
WHERE (ae.agent_name IN ('task-manager', 'bash-executor') OR ae.agent_type = 'internal')
  AND ae.status = 'running'
GROUP BY s.status
ORDER BY n_executions DESC;

\echo '== 4. RUNNING internal rows per week of start time =='
SELECT date_trunc('week', started_at) AS week_start,
       count(*) AS n
FROM agent_executions
WHERE (agent_name IN ('task-manager', 'bash-executor') OR agent_type = 'internal')
  AND status = 'running'
GROUP BY date_trunc('week', started_at)
ORDER BY week_start;

ROLLBACK;
