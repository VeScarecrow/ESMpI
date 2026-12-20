#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ESMpI command line: ``python predict.py SEQ...`` or ``python -m esmpi``.

Same options as ``python -m esmpi``; this file exists so a checkout can be
used without installing anything.
"""
from esmpi.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
