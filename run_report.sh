#!/bin/bash
# Generate project report document

# Activate virtual environment
source .venv/bin/activate

echo "=========================================="
echo "Generating Project Report"
echo "=========================================="
echo ""

python3 generate_blood_group_report.py

if [ $? -eq 0 ]; then
    echo ""
    echo "Report generated successfully!"
    REPORT_FILE="95.AI-Driven Classification & Prediction of Blood Groups through Image Processing.docx"
    if [ -f "$REPORT_FILE" ]; then
        echo "Location: $(pwd)/$REPORT_FILE"
        echo ""
        echo "To open the report:"
        echo "  xdg-open \"$REPORT_FILE\""
    fi
fi
