-- PostgreSQL: Tomorrow's final schedule ordered by technician and slot start (IST)
SELECT
    t.id AS technician_id,
    t.full_name AS technician_name,
    t.service_area,
    fs.visit_id,
    c.full_name AS customer_name,
    v.appliance_type,
    fs.slot_start AT TIME ZONE 'Asia/Kolkata' AS slot_start_ist,
    fs.slot_end AT TIME ZONE 'Asia/Kolkata' AS slot_end_ist,
    fs.status,
    fs.source
FROM final_schedule fs
JOIN technicians t ON t.id = fs.technician_id
JOIN customers c ON c.id = fs.customer_id
JOIN visits v ON v.id = fs.visit_id
WHERE (fs.slot_start AT TIME ZONE 'Asia/Kolkata')::date
      = ((NOW() AT TIME ZONE 'Asia/Kolkata') + INTERVAL '1 day')::date
  AND fs.status <> 'cancelled'
ORDER BY t.id, fs.slot_start;

/*
-- MongoDB (mongosh / PyMongo filter): Find all cases escalated to humans
db.decision_logs.find(
  {
    $or: [
      { decision_type: "escalate" },
      { outcome: "escalated" },
      { "metadata.needs_human_handoff": true }
    ]
  },
  {
    run_id: 1,
    visit_id: 1,
    decision_type: 1,
    outcome: 1,
    rationale: 1,
    "metadata.customer_id": 1,
    "metadata.safety_flags": 1,
    "metadata.opted_out": 1,
    created_at: 1
  }
).sort({ created_at: -1 });
*/
