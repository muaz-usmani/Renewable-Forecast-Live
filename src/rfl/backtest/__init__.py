"""Phase 2, the backtest (docs/plan.md 5): run every model, score it, choose the first live model.

    stats    daily losses, Diebold-Mariano test, block-bootstrap intervals, calibration
    jobs     queue the backtest's training and GPU runs on ClearML, and fetch their results
    select   choose the live model per technology on the val year only
"""
