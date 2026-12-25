# JARVIS Science & Engineering — architecture proposal v1
Status: proposed design, not implemented or accepted. Existing roadmap gates remain in force.

## Scope / Назначение
Civilian engineering, scientific research, industrial diagnostics, assistive robotics and protective safety systems. No weapon design or autonomous harmful actions.
Гражданское машиностроение, исследования, промышленная диагностика, вспомогательная робототехника и безопасность.

## Boundaries / Границы
- Native neural core: versioned tokenizer, architecture, checkpoints, training and independent evaluation. No mandatory external model.
- Knowledge: provenance, licensing, retrieval, uncertainty, isolated evaluation sets.
- Mathematics: exact arithmetic, symbolic and numerical methods, units, tolerances.
- Engineering: civilian CAD, geometry, materials reference, simulation and reproducible experiments.
- Software: isolated execution, resource quotas, reviewed changes.
- Voice and vision: separately trained models, consented datasets, offline interfaces.
- Robotics: simulation first, read-only telemetry by default, independent hardware safety controller, human authorization, emergency stop. No direct neural control of actuators.
- Security: least privilege, local secrets, audit logs, signed releases, recovery.
- Orchestration: typed requests/results, versioned schemas, explicit capabilities, deadlines and cancellation. Outputs include provenance, units where relevant, uncertainty and verification status.

## Acceptance / Приёмка
N4: reproducible native training, held-out evaluation, checkpoint recovery; no promotion on regression.
N5: independent CPU inference parity.
Later modules: unit and integration tests, independent numerical references, simulation validation, threat review and human approval before physical deployment.
No physical acceptance claimed without actual equipment tests.

## Sequence / Очередность
1. Recover and verify native model artifacts and baseline.
2. Mathematical curriculum and independent evaluator.
3. Typed module contracts and verified civilian numerical tools.
4. Knowledge, voice, vision and engineering interfaces.
5. Civilian digital laboratory and simulation.
6. Assistive robotics prototypes only after independent safety review.

RU: Каждый модуль развивается независимо, имеет версию интерфейса, журнал проверок и критерии приёмки. Нейросеть не заменяет точный вычислитель или аппаратную защиту. Новые веса не активируются при регрессии. Физические устройства по умолчанию недоступны для управления. Существующие этапы N0–N9 не отменяются. Серверные и аппаратные проверки отложены до появления среды.
