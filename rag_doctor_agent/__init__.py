"""RAG doctor agent: symptom-to-doctor recommendation grounded in a doctor-card index.

Standalone package (it never imports the application's ``main`` package). The application
wraps it in ``main.services.recommender.DoctorRecommender``; other entry points are
``rag_doctor_agent.main.agent.graph.build_and_run_agent`` (JSON in, ``OutputSchema`` out),
the Flask wrapper ``rag_doctor_agent.a2a_wrapper`` and the CLIs ``run_sample``, ``manager_cli``
and ``ingest``.
"""
