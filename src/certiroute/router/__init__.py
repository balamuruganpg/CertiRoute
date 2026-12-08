"""Prompt-side routing: features, scope, threshold policy, and learned scores.

``LearnedPredictor`` scores prompts with a logistic surface model.
``eval.fit_router`` fits that model on router-training rows only. The gateway
loads the frozen weights through ``load_predictor`` and uses them on in-scope
requests. ``LengthPredictor`` remains the length baseline.
"""
