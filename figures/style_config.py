# Shared style configuration for agent-security-injection paper figures
# NeurIPS / USENIX Security double-column format

COLORS = {
    'method':   '#2196F3',   # primary method — blue
    'baseline': '#9E9E9E',   # baselines — gray
    'ablation': '#FF9800',   # ablations — orange
    'highlight':'#F44336',   # key finding — red
    'positive': '#4CAF50',   # positive result — green
    'purple':   '#9C27B0',
    'teal':     '#009688',
    # paper-specific
    'di':       '#4C72B0',   # Direct-Instruction payloads — blue
    'ps':       '#DD8452',   # Parameter-Specification payloads — orange
    'layer0':   '#4CAF50',   # Layer-0 (confinement)
    'layer1':   '#FF9800',   # Layer-1 (text/arg-level)
    'layer2':   '#2196F3',   # Layer-2 (reasoning/IFC)
    'camel':    '#2196F3',   # CaMeL defense
    'causal':   '#FF9800',   # CausalArmor
    'tcfi':     '#009688',   # TCFI defense
    'danger':   '#F44336',   # high ASR / danger
    'safe':     '#4CAF50',   # blocked / safe
}

FONT_SIZE       = 11
TITLE_SIZE      = 13
LABEL_SIZE      = 12
TICK_SIZE       = 10
LEGEND_SIZE     = 9
LINE_WIDTH      = 2.0
MARKER_SIZE     = 8
FIG_WIDTH       = 5.5    # single-column (inches)
FIG_WIDTH_FULL  = 10.5   # double-column (inches)
FIG_HEIGHT      = 5.0
DPI             = 300
TITLE_PAD       = 12
LABEL_PAD       = 8
