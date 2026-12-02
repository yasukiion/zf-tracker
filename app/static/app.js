document.addEventListener('DOMContentLoaded', () => {
  const form = document.getElementById('analysis-form');
  if (!form) return;
  const RETAIN_KEY = 'feature_app_retained_fields_v2';
  const APPLY_RETAINED_ONCE_KEY = 'feature_app_apply_retained_once';
  const RETAIN_TTL_MS = 24 * 60 * 60 * 1000;
  const retainedFieldNames = [
    'test_type',
    'tank_shape',
    'frame_rate',
    'outlier_threshold_mm',
    'long_gap_threshold_frames',
    'event_judge_unit',
    'event_judge_value',
    'event_area_a',
    'event_area_b',
    'pixel_per_mm',
    'scale_mm_1',
    'scale_px_1',
    'scale_mm_2',
    'scale_px_2',
    'rect_left',
    'rect_right',
    'rect_top',
    'rect_bottom',
    'rotation_deg',
    'circle_center_x',
    'circle_center_y',
    'circle_diameter',
    'square_x_divisions',
    'square_y_divisions',
    'circle_radial_divisions',
    'circle_angular_divisions',
    'start_time_min',
    'start_time_sec',
    'end_time_min',
    'end_time_sec',
    'smoothing_enabled',
    'smoothing_window',
    'smoothing_window_unit',
    'smoothing_sigma',
    'freezing_distance_mm',
    'freezing_duration_sec',
  ];
  const orangeFieldNames = [
    'pixel_per_mm',
    'scale_mm_1',
    'scale_px_1',
    'scale_mm_2',
    'scale_px_2',
    'rect_left',
    'rect_right',
    'rect_top',
    'rect_bottom',
    'rotation_deg',
    'circle_center_x',
    'circle_center_y',
    'circle_diameter',
  ];

  const testTypeSelect = document.getElementById('test-type');
  const tankShapeInput = document.getElementById('tank-shape');
  const presetField = document.getElementById('preset-field');
  const presets = window.APP_PRESETS || {};
  const pageTitles = window.APP_PAGE_TITLES || {};
  const demoData = window.APP_DEMO_DATA || {};
  const pageTitleEl = document.getElementById('page-title');
  const eventJudgeUnitInput = document.getElementById('event-judge-unit');
  const eventJudgeValueInput = form.elements.namedItem('event_judge_value');
  let retainedSnapshot = null;
  const mmPerPixInput = form.elements.namedItem('pixel_per_mm');
  const clientTimezoneInput = form.elements.namedItem('client_timezone');
  const outputNameInput = form.elements.namedItem('output_file_name');
  const fileInput = form.elements.namedItem('data_file');
  const fileNameDisplay = document.querySelector('.file-name-display');
  const newAnalysisLink = document.getElementById('new-analysis-link');
  const scaleFields = [
    [form.elements.namedItem('scale_mm_1'), form.elements.namedItem('scale_px_1')],
    [form.elements.namedItem('scale_mm_2'), form.elements.namedItem('scale_px_2')],
  ];
  const rectLeftInput = form.elements.namedItem('rect_left');
  const rectRightInput = form.elements.namedItem('rect_right');
  const rectTopInput = form.elements.namedItem('rect_top');
  const rectBottomInput = form.elements.namedItem('rect_bottom');
  const circleDiameterInput = form.elements.namedItem('circle_diameter');
  const divisionRules = [
    { name: 'square_x_divisions', min: 1, max: 200, label: 'X Divisions' },
    { name: 'square_y_divisions', min: 1, max: 200, label: 'Y Divisions' },
    { name: 'circle_radial_divisions', min: 1, max: 200, label: 'Radial Divisions' },
    { name: 'circle_angular_divisions', min: 1, max: 200, label: 'Angular Divisions' },
  ];
  const fieldLabelMap = {
    data_file: 'Trajectory file',
    output_file_name: 'Output file name',
    frame_rate: 'Frame rate',
    outlier_threshold_mm: 'Outlier threshold',
    long_gap_threshold_frames: 'Long-term missing data threshold',
    event_judge_value: 'Zone duration threshold',
    event_area_a: 'Zone definition (A)',
    event_area_b: 'Zone definition (B)',
    pixel_per_mm: 'Scaling Factor',
    scale_mm_1: 'Scale mm (1)',
    scale_px_1: 'Scale pix (1)',
    scale_mm_2: 'Scale mm (2)',
    scale_px_2: 'Scale pix (2)',
    rect_left: 'Left',
    rect_right: 'Right',
    rect_top: 'Top',
    rect_bottom: 'Bottom',
    rotation_deg: 'degree',
    circle_center_x: 'Center X',
    circle_center_y: 'Center Y',
    circle_diameter: 'Diameter',
    square_x_divisions: 'X Divisions',
    square_y_divisions: 'Y Divisions',
    circle_radial_divisions: 'Radial Divisions',
    circle_angular_divisions: 'Angular Divisions',
    start_time_min: 'Start time (min)',
    start_time_sec: 'Start time (sec)',
    end_time_min: 'End time (min)',
    end_time_sec: 'End time (sec)',
    smoothing_window: 'Smoothing Window',
    smoothing_sigma: 'Sigma',
    freezing_distance_mm: 'Instantaneous Rate of Freezing Exclusion',
    freezing_duration_sec: 'Freeze Exclusion Duration',
  };

  const currentTankShape = () => tankShapeInput?.value || (testTypeSelect?.value === 'OFT' ? 'CIRCLE' : 'RECTANGLE');

  const applyPageTitle = (presetName) => {
    const title = pageTitles[presetName];
    if (!title) return;
    if (pageTitleEl) pageTitleEl.textContent = title;
    document.title = title;
  };

  const syncPresetButtons = (presetName) => {
    document.querySelectorAll('.preset-button').forEach((button) => {
      button.classList.toggle('active', button.dataset.preset === presetName);
    });
  };

  const demoLink = document.getElementById('demo-data-link');
  const demoMissing = document.getElementById('demo-data-missing');
  const applyDemoTankButton = document.getElementById('apply-demo-tank');

  const currentPresetName = () => presetField?.value || 'NNT';

  const syncDemoData = (presetName) => {
    const demo = demoData[presetName] || demoData.NNT;
    const hasCsv = Boolean(demo && demo.csv_url);
    const hasTank = Boolean(demo && demo.fields);
    if (demoLink) {
      demoLink.classList.toggle('hidden', !hasCsv);
      if (hasCsv) {
        demoLink.href = demo.csv_url;
        demoLink.setAttribute('download', demo.filename || 'demo.csv');
      }
    }
    if (demoMissing) {
      demoMissing.classList.toggle('hidden', hasCsv);
    }
    if (applyDemoTankButton) {
      applyDemoTankButton.disabled = !hasTank;
    }
  };

  if (applyDemoTankButton) {
    applyDemoTankButton.addEventListener('click', () => {
      const demo = demoData[currentPresetName()];
      if (!demo || !demo.fields) return;
      Object.entries(demo.fields).forEach(([key, value]) => {
        const element = form.elements.namedItem(key);
        if (!element || element.type === 'file') return;
        element.value = value;
      });
      recalcScale();
      validateTankInputs();
      updateRetainedHighlights();
    });
  }

  const toggleSections = (shape) => {
    const setShapeVisibilityAndEnabled = (targetShape, enabled) => {
      document.querySelectorAll(`[data-shape="${targetShape}"]`).forEach((section) => {
        section.classList.toggle('hidden', !enabled);
        section.querySelectorAll('input, select, textarea').forEach((element) => {
          element.disabled = !enabled;
        });
      });
    };
    const resolved = shape || currentTankShape();
    setShapeVisibilityAndEnabled('rectangle', resolved === 'RECTANGLE');
    setShapeVisibilityAndEnabled('circle', resolved === 'CIRCLE');
  };

  const frameRateValue = () => {
    const fps = Number(form.elements.namedItem('frame_rate')?.value);
    return Number.isFinite(fps) && fps > 0 ? fps : 30;
  };

  const currentJudgeUnit = () => (eventJudgeUnitInput?.value === 'sec' ? 'sec' : 'frame');

  const setJudgeUnit = (nextUnit, { convert = true } = {}) => {
    if (!eventJudgeUnitInput || !eventJudgeValueInput) return;
    const prevUnit = currentJudgeUnit();
    const fps = frameRateValue();
    let value = Number(eventJudgeValueInput.value);
    if (convert && Number.isFinite(value) && prevUnit !== nextUnit) {
      if (prevUnit === 'frame' && nextUnit === 'sec') {
        value = value / fps;
      } else if (prevUnit === 'sec' && nextUnit === 'frame') {
        value = Math.round(value * fps);
      }
      eventJudgeValueInput.value = String(value);
    }
    eventJudgeUnitInput.value = nextUnit;
    document.querySelectorAll('.unit-toggle-button[data-unit]').forEach((button) => {
      button.classList.toggle('active', button.dataset.unit === nextUnit);
    });
  };

  const updateRetainedHighlights = () => {
    orangeFieldNames.forEach((name) => {
      const element = form.elements.namedItem(name);
      if (!element) return;
      const row = element.closest('.param-row.orange-theme')
        || element.closest('.scale-row')
        || element.closest('.scale-cal-area');
      if (!row) return;
      const matches = Boolean(
        retainedSnapshot
        && Object.prototype.hasOwnProperty.call(retainedSnapshot, name)
        && String(element.value) === String(retainedSnapshot[name])
      );
      row.classList.toggle('retained-match', matches);
    });
  };

  const formatNumber = (value) => {
    if (!Number.isFinite(value)) return '';
    return String(Math.round(value * 1e6) / 1e6);
  };

  const recalcScale = () => {
    if (!mmPerPixInput) return;
    const ratios = [];
    scaleFields.forEach(([mmEl, pxEl]) => {
      if (!mmEl || !pxEl) return;
      const mm = Number(mmEl.value);
      const px = Number(pxEl.value);
      if (mm > 0 && px > 0) {
        ratios.push(mm / px);
      }
    });
    if (ratios.length > 0) {
      const avg = ratios.reduce((sum, v) => sum + v, 0) / ratios.length;
      mmPerPixInput.value = formatNumber(avg);
      mmPerPixInput.readOnly = true;
    } else {
      mmPerPixInput.readOnly = false;
    }
  };

  const parseFiniteNumber = (input) => {
    if (!input) return null;
    const value = Number(input.value);
    return Number.isFinite(value) ? value : null;
  };

  const isFormField = (element) => (
    element instanceof HTMLInputElement
      || element instanceof HTMLSelectElement
      || element instanceof HTMLTextAreaElement
  );

  const getFieldLabel = (field) => fieldLabelMap[field.name] || field.name || 'This field';

  const applyEnglishNativeValidityMessage = (field) => {
    if (!isFormField(field) || typeof field.setCustomValidity !== 'function') return;
    if (field.validity?.customError && field.validationMessage) return;

    field.setCustomValidity('');
    const validity = field.validity;
    if (!validity || validity.valid) return;

    const label = getFieldLabel(field);
    if (validity.valueMissing) {
      field.setCustomValidity(`${label} is required.`);
      return;
    }
    if (validity.badInput) {
      field.setCustomValidity(`${label} must be a valid number.`);
      return;
    }
    if (validity.typeMismatch) {
      field.setCustomValidity(`${label} has an invalid format.`);
      return;
    }
    if (validity.rangeUnderflow) {
      const min = field.getAttribute('min');
      field.setCustomValidity(`${label} must be greater than or equal to ${min}.`);
      return;
    }
    if (validity.rangeOverflow) {
      const max = field.getAttribute('max');
      field.setCustomValidity(`${label} must be less than or equal to ${max}.`);
      return;
    }
    if (validity.stepMismatch) {
      field.setCustomValidity(`${label} has an invalid step value.`);
      return;
    }
    if (validity.patternMismatch) {
      field.setCustomValidity(`${label} has an invalid format.`);
    }
  };

  const validateDivisionInputs = () => {
    let hasError = false;
    divisionRules.forEach((rule) => {
      const input = form.elements.namedItem(rule.name);
      if (!input) return;
      input.setCustomValidity('');
      const value = Number(input.value);
      if (!Number.isFinite(value)) return;
      if (value < rule.min || value > rule.max) {
        input.setCustomValidity(`${rule.label} must be between ${rule.min} and ${rule.max}.`);
        hasError = true;
      }
    });
    return hasError;
  };

  const validateScaleFactorInput = () => {
    if (!mmPerPixInput) return false;
    mmPerPixInput.setCustomValidity('');
    const value = Number(mmPerPixInput.value);
    if (!Number.isFinite(value) || value <= 0) {
      mmPerPixInput.setCustomValidity('Scale factor must be greater than 0.');
      return true;
    }
    return false;
  };

  const validateTankInputs = () => {
    let hasError = false;

    [rectLeftInput, rectRightInput, rectTopInput, rectBottomInput, circleDiameterInput].forEach((input) => {
      if (input) input.setCustomValidity('');
    });

    const tankShape = currentTankShape();
    if (tankShape === 'RECTANGLE') {
      const left = parseFiniteNumber(rectLeftInput);
      const right = parseFiniteNumber(rectRightInput);
      const top = parseFiniteNumber(rectTopInput);
      const bottom = parseFiniteNumber(rectBottomInput);

      if (left !== null && right !== null && left >= right) {
        rectRightInput?.setCustomValidity('right must be greater than left.');
        hasError = true;
      }
      if (top !== null && bottom !== null && top >= bottom) {
        rectBottomInput?.setCustomValidity('bottom must be greater than top.');
        hasError = true;
      }
    } else {
      const diameter = parseFiniteNumber(circleDiameterInput);
      if (diameter !== null && diameter <= 0) {
        circleDiameterInput?.setCustomValidity('diameter must be greater than 0.');
        hasError = true;
      }
    }

    if (validateDivisionInputs()) {
      hasError = true;
    }
    if (validateScaleFactorInput()) {
      hasError = true;
    }

    return hasError;
  };

  if (clientTimezoneInput && typeof Intl !== 'undefined') {
    const tz = Intl.DateTimeFormat().resolvedOptions().timeZone;
    if (tz) {
      clientTimezoneInput.value = tz;
    }
  }

  const smoothingEnabledInput = document.getElementById('smoothing-enabled');
  const smoothingWindowUnitInput = document.getElementById('smoothing-window-unit');

  const currentSmoothingOn = () => smoothingEnabledInput?.value === '1';

  const syncSmoothingAvailability = () => {
    const enabled = currentSmoothingOn();
    document.querySelectorAll('[data-smoothing-fields]').forEach((row) => {
      row.classList.toggle('is-disabled', !enabled);
      row.querySelectorAll('input').forEach((input) => {
        input.disabled = !enabled;
      });
    });
  };

  const setSmoothingWindowUnit = (nextUnit, { convert = true } = {}) => {
    if (!smoothingWindowUnitInput) return;
    const windowInput = form.elements.namedItem('smoothing_window');
    const prevUnit = smoothingWindowUnitInput.value === 'sec' ? 'sec' : 'frame';
    if (convert && windowInput && prevUnit !== nextUnit) {
      const fps = frameRateValue();
      let value = Number(windowInput.value);
      if (Number.isFinite(value)) {
        if (prevUnit === 'frame' && nextUnit === 'sec') {
          value = value / fps;
        } else if (prevUnit === 'sec' && nextUnit === 'frame') {
          value = Math.round(value * fps);
        }
        windowInput.value = String(value);
      }
    }
    smoothingWindowUnitInput.value = nextUnit;
    document.querySelectorAll('.unit-toggle-button[data-window-unit]').forEach((button) => {
      button.classList.toggle('active', button.dataset.windowUnit === nextUnit);
    });
  };

  // 0.01, then 0.05, 0.10, 0.15, … up to 30. A single HTML step cannot express that.
  const nextSmoothingSigma = (rawValue, direction) => {
    const minUnits = 1;
    const maxUnits = 3000;
    const gridUnits = 5;
    const eps = 1e-6;
    const parsed = Number(rawValue);
    let units = Number.isFinite(parsed) ? parsed * 100 : minUnits;
    units = Math.min(maxUnits, Math.max(minUnits, units));
    if (direction > 0) {
      const steps = Math.floor((units + eps) / gridUnits);
      units = Math.min(maxUnits, (steps + 1) * gridUnits);
    } else if (units <= gridUnits + eps) {
      units = minUnits;
    } else {
      const steps = Math.ceil((units - eps) / gridUnits);
      units = (steps - 1) * gridUnits;
    }
    return (units / 100).toFixed(2);
  };

  const sigmaEditingTypes = new Set([
    'insertText',
    'insertFromPaste',
    'insertFromDrop',
    'insertCompositionText',
    'insertFromYank',
    'deleteContentBackward',
    'deleteContentForward',
    'deleteByCut',
    'deleteContent',
    'historyUndo',
    'historyRedo',
  ]);

  const sigmaInput = form.querySelector('[data-sigma-step]');
  if (sigmaInput) {
    let sigmaBeforeStep = sigmaInput.value;
    let applyingSigmaStep = false;

    const applySigmaStep = (direction) => {
      applyingSigmaStep = true;
      sigmaInput.value = nextSmoothingSigma(sigmaBeforeStep, direction);
      sigmaBeforeStep = sigmaInput.value;
      applyingSigmaStep = false;
    };

    sigmaInput.addEventListener('focus', () => {
      sigmaBeforeStep = sigmaInput.value;
    });

    sigmaInput.addEventListener('keydown', (event) => {
      if (sigmaInput.disabled) return;
      if (event.key !== 'ArrowUp' && event.key !== 'ArrowDown') return;
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      event.preventDefault();
      applySigmaStep(event.key === 'ArrowUp' ? 1 : -1);
    });

    // step="any" makes the spinner jump by 1. From 1.0 that lands on 0, below min,
    // so the down click is dropped and no input event fires. A 0.01 step stays in range.
    const armFineSpinnerStep = (event) => {
      if (sigmaInput.disabled || event.button !== 0) return;
      const rect = sigmaInput.getBoundingClientRect();
      if (event.clientX < rect.right - 18) return;
      sigmaInput.step = '0.01';
    };
    sigmaInput.addEventListener('mousedown', armFineSpinnerStep, true);
    window.addEventListener('mouseup', () => {
      sigmaInput.step = 'any';
    });

    sigmaInput.addEventListener('input', (event) => {
      if (applyingSigmaStep) return;
      if (sigmaEditingTypes.has(event.inputType)) {
        sigmaBeforeStep = sigmaInput.value;
        return;
      }
      const native = Number(sigmaInput.value);
      const previous = Number(sigmaBeforeStep);
      if (!Number.isFinite(native) || !Number.isFinite(previous) || native === previous) {
        sigmaInput.value = sigmaBeforeStep;
        return;
      }
      applySigmaStep(native > previous ? 1 : -1);
    });
  }

  const setSmoothingEnabled = (nextValue) => {
    if (!smoothingEnabledInput) return;
    smoothingEnabledInput.value = nextValue;
    document.querySelectorAll('.unit-toggle-button[data-smoothing]').forEach((button) => {
      button.classList.toggle('active', button.dataset.smoothing === nextValue);
    });
    syncSmoothingAvailability();
  };

  toggleSections(currentTankShape());
  setJudgeUnit(currentJudgeUnit(), { convert: false });
  setSmoothingEnabled(smoothingEnabledInput?.value === '1' ? '1' : '0');
  setSmoothingWindowUnit(smoothingWindowUnitInput?.value === 'sec' ? 'sec' : 'frame', { convert: false });
  syncDemoData(currentPresetName());
  validateTankInputs();

  document.querySelectorAll('.unit-toggle-button[data-unit]').forEach((button) => {
    button.addEventListener('click', () => {
      setJudgeUnit(button.dataset.unit || 'frame');
    });
  });
  document.querySelectorAll('.unit-toggle-button[data-smoothing]').forEach((button) => {
    button.addEventListener('click', () => {
      setSmoothingEnabled(button.dataset.smoothing || '0');
    });
  });
  document.querySelectorAll('.unit-toggle-button[data-window-unit]').forEach((button) => {
    button.addEventListener('click', () => {
      setSmoothingWindowUnit(button.dataset.windowUnit || 'frame');
    });
  });

  document.querySelectorAll('.preset-button').forEach((button) => {
    button.addEventListener('click', () => {
      const presetName = button.dataset.preset;
      const preset = presets[presetName];
      if (!preset) return;
      Object.entries(preset).forEach(([key, value]) => {
        const element = form.elements.namedItem(key);
        if (!element || element.type === 'file') return;
        element.value = value;
      });
      if (testTypeSelect && preset.test_type) {
        testTypeSelect.value = preset.test_type;
      }
      if (tankShapeInput && preset.tank_shape) {
        tankShapeInput.value = preset.tank_shape;
      }
      if (presetField) {
        presetField.value = presetName;
      }
      applyPageTitle(presetName);
      syncPresetButtons(presetName);
      syncDemoData(presetName);
      toggleSections(preset.tank_shape || currentTankShape());
      setJudgeUnit(preset.event_judge_unit || 'frame', { convert: false });
      setSmoothingEnabled(preset.smoothing_enabled === '1' ? '1' : '0');
      recalcScale();
      validateTankInputs();
      updateRetainedHighlights();
    });
  });

  if (testTypeSelect) {
    testTypeSelect.addEventListener('change', () => {
      toggleSections(currentTankShape());
      if (presetField) {
        presetField.value = 'custom';
      }
      validateTankInputs();
    });
  }

  scaleFields.forEach(([mmEl, pxEl]) => {
    if (mmEl) mmEl.addEventListener('input', recalcScale);
    if (pxEl) pxEl.addEventListener('input', recalcScale);
  });
  if (mmPerPixInput) {
    mmPerPixInput.addEventListener('input', validateTankInputs);
    mmPerPixInput.addEventListener('change', validateTankInputs);
  }
  recalcScale();

  const DURATION_SLIDER_MAX_SEC = 150 * 60;

  const durationStartRange = document.getElementById('duration-start-range');
  const durationEndRange = document.getElementById('duration-end-range');
  const durationRangeFill = document.getElementById('duration-range-fill');
  const durationStartReadout = document.getElementById('duration-start-readout');
  const durationEndReadout = document.getElementById('duration-end-readout');
  const startMinInput = form.elements.namedItem('start_time_min');
  const startSecInput = form.elements.namedItem('start_time_sec');
  const endMinInput = form.elements.namedItem('end_time_min');
  const endSecInput = form.elements.namedItem('end_time_sec');

  const toTotalSec = (minEl, secEl) => (
    (Number(minEl?.value) || 0) * 60 + (Number(secEl?.value) || 0)
  );

  const writeMinSec = (minEl, secEl, total, fractionDigits = 2) => {
    const clamped = Math.max(0, Number(total) || 0);
    let mins = Math.floor(clamped / 60 + 1e-9);
    const factor = 10 ** fractionDigits;
    let secs = Math.round((clamped - mins * 60) * factor) / factor;
    if (secs >= 60) {
      mins += 1;
      secs = 0;
    }
    if (minEl) minEl.value = String(mins);
    if (secEl) secEl.value = String(secs);
  };

  const formatClock = (total) => {
    const clamped = Math.max(0, Number(total) || 0);
    const mins = Math.floor(clamped / 60);
    const secs = Math.round(clamped - mins * 60);
    return `${mins}:${String(secs).padStart(2, '0')}`;
  };

  const syncDurationSlider = () => {
    if (!durationStartRange || !durationEndRange) return;
    let start = toTotalSec(startMinInput, startSecInput);
    let end = toTotalSec(endMinInput, endSecInput);
    if (end <= 0) end = DURATION_SLIDER_MAX_SEC;
    if (end < start) end = start;
    start = Math.min(start, DURATION_SLIDER_MAX_SEC);
    end = Math.min(end, DURATION_SLIDER_MAX_SEC);
    const max = DURATION_SLIDER_MAX_SEC;
    durationStartRange.min = '0';
    durationEndRange.min = '0';
    durationStartRange.max = String(max);
    durationEndRange.max = String(max);
    durationStartRange.value = String(start);
    durationEndRange.value = String(end);
    const span = Math.max(max, 1e-6);
    if (durationRangeFill) {
      durationRangeFill.style.left = `${(start / span) * 100}%`;
      durationRangeFill.style.width = `${((end - start) / span) * 100}%`;
    }
    if (durationStartReadout) durationStartReadout.textContent = formatClock(start);
    if (durationEndReadout) durationEndReadout.textContent = formatClock(end);
  };

  const applyDurationFromSlider = (which) => {
    let start = Number(durationStartRange?.value);
    let end = Number(durationEndRange?.value);
    if (!Number.isFinite(start)) start = 0;
    if (!Number.isFinite(end)) end = DURATION_SLIDER_MAX_SEC;
    if (which === 'start' && start > end) start = end;
    if (which === 'end' && end < start) end = start;
    writeMinSec(startMinInput, startSecInput, start);
    writeMinSec(endMinInput, endSecInput, end);
    syncDurationSlider();
  };

  let durationReadToken = 0;
  let durationEditedDuringRead = false;

  const trajectoryCells = (line) => line.split(/[\s,;]+/).map((cell) => cell.trim()).filter(Boolean);

  const looksLikeNumericCell = (value) => {
    const text = String(value ?? '').trim();
    if (!text) return false;
    if (/^[+-]?nan$/i.test(text)) return true;
    return Number.isFinite(Number(text));
  };

  const trajectorySpanFramesFromText = (text) => {
    const lines = String(text || '')
      .replace(/^\uFEFF/, '')
      .split(/\r?\n/)
      .map((line) => line.trim())
      .filter(Boolean);
    if (!lines.length) return null;
    const first = trajectoryCells(lines[0]);
    const header = first.length > 0 && !first.every(looksLikeNumericCell);
    const rows = header ? lines.slice(1) : lines;
    if (!rows.length) return null;
    const frameIndex = header ? first.findIndex((cell) => cell.toLowerCase() === 'frame') : -1;
    if (frameIndex >= 0) {
      let minFrame = Infinity;
      let maxFrame = -Infinity;
      rows.forEach((line) => {
        const value = Number(trajectoryCells(line)[frameIndex]);
        if (!Number.isFinite(value)) return;
        minFrame = Math.min(minFrame, value);
        maxFrame = Math.max(maxFrame, value);
      });
      if (minFrame === Infinity) return null;
      return maxFrame - minFrame;
    }
    return Math.max(rows.length - 1, 0);
  };

  const durationSecondsForSpan = (span, fps) => {
    if (span === null || !Number.isFinite(fps) || fps <= 0) return null;
    const exact = span / fps;
    const ceiled = Math.ceil(exact - 1e-9);
    return Math.min(DURATION_SLIDER_MAX_SEC, Math.max(ceiled, 1));
  };

  const applyFileDuration = (span, fps) => {
    const end = durationSecondsForSpan(span, fps);
    if (end === null) return;
    writeMinSec(startMinInput, startSecInput, 0);
    writeMinSec(endMinInput, endSecInput, end, 0);
    syncDurationSlider();
  };

  durationStartRange?.addEventListener('input', () => {
    durationEditedDuringRead = true;
    applyDurationFromSlider('start');
  });
  durationEndRange?.addEventListener('input', () => {
    durationEditedDuringRead = true;
    applyDurationFromSlider('end');
  });
  [startMinInput, startSecInput, endMinInput, endSecInput].forEach((el) => {
    el?.addEventListener('input', () => {
      durationEditedDuringRead = true;
      syncDurationSlider();
    });
    el?.addEventListener('change', syncDurationSlider);
  });
  syncDurationSlider();

  const loadRetained = () => {
    try {
      const raw = window.localStorage.getItem(RETAIN_KEY);
      if (!raw) return;
      const payload = JSON.parse(raw);
      if (!payload || typeof payload !== 'object') return;
      if (!payload.savedAt || (Date.now() - Number(payload.savedAt)) > RETAIN_TTL_MS) {
        window.localStorage.removeItem(RETAIN_KEY);
        return;
      }
      const values = payload.values || {};
      retainedFieldNames.forEach((name) => {
        const element = form.elements.namedItem(name);
        if (!element) return;
        if (Object.prototype.hasOwnProperty.call(values, name)) {
          element.value = values[name];
        }
      });
      toggleSections(currentTankShape());
      if (presetField) {
        const testType = testTypeSelect?.value || 'NNT';
        const tankShape = currentTankShape();
        if (testType === 'NNT') presetField.value = 'NNT';
        else if (tankShape === 'RECTANGLE') presetField.value = 'OFT_RECT';
        else presetField.value = 'OFT';
        applyPageTitle(presetField.value);
        syncPresetButtons(presetField.value);
        syncDemoData(presetField.value);
      }
      setSmoothingEnabled(smoothingEnabledInput?.value === '1' ? '1' : '0');
      setJudgeUnit(currentJudgeUnit(), { convert: false });
      setSmoothingWindowUnit(
        smoothingWindowUnitInput?.value === 'sec' ? 'sec' : 'frame',
        { convert: false },
      );
      recalcScale();
      validateTankInputs();
      syncDurationSlider();
      retainedSnapshot = { ...values };
      updateRetainedHighlights();
    } catch (_) {
      window.localStorage.removeItem(RETAIN_KEY);
    }
  };

  const saveRetained = () => {
    const values = {};
    retainedFieldNames.forEach((name) => {
      const element = form.elements.namedItem(name);
      if (!element) return;
      values[name] = element.value;
    });
    window.localStorage.setItem(
      RETAIN_KEY,
      JSON.stringify({
        savedAt: Date.now(),
        values,
      }),
    );
  };

  const shouldApplyRetained = window.sessionStorage.getItem(APPLY_RETAINED_ONCE_KEY) === '1';
  if (shouldApplyRetained) {
    loadRetained();
    window.sessionStorage.removeItem(APPLY_RETAINED_ONCE_KEY);
  }

  if (newAnalysisLink) {
    newAnalysisLink.addEventListener('click', () => {
      saveRetained();
      window.sessionStorage.setItem(APPLY_RETAINED_ONCE_KEY, '1');
    });
  }

  if (fileInput) {
    fileInput.addEventListener('change', () => {
      const file = fileInput.files && fileInput.files[0];
      if (!file) return;
      if (fileNameDisplay) {
        fileNameDisplay.textContent = file.name;
      }
      const lower = file.name.toLowerCase();
      if (lower.endsWith('.csv') && outputNameInput) {
        outputNameInput.value = file.name.replace(/\.csv$/i, '');
      }
      const token = ++durationReadToken;
      durationEditedDuringRead = false;
      const fpsAtUpload = Number(form.elements.namedItem('frame_rate')?.value);
      const reader = new FileReader();
      reader.onload = () => {
        if (token !== durationReadToken || durationEditedDuringRead) return;
        const span = trajectorySpanFramesFromText(String(reader.result || ''));
        if (span === null) return;
        applyFileDuration(span, fpsAtUpload);
      };
      reader.readAsText(file);
    });
  }

  [
    'rect_left',
    'rect_right',
    'rect_top',
    'rect_bottom',
    'circle_diameter',
    'square_x_divisions',
    'square_y_divisions',
    'circle_radial_divisions',
    'circle_angular_divisions',
  ].forEach((name) => {
    const input = form.elements.namedItem(name);
    if (!input) return;
    input.addEventListener('input', validateTankInputs);
    input.addEventListener('change', validateTankInputs);
  });

  Array.from(form.elements).forEach((element) => {
    if (!isFormField(element)) return;
    element.addEventListener('input', () => {
      element.setCustomValidity('');
      validateTankInputs();
      updateRetainedHighlights();
    });
    element.addEventListener('change', () => {
      element.setCustomValidity('');
      validateTankInputs();
      updateRetainedHighlights();
    });
  });

  form.addEventListener('invalid', (event) => {
    applyEnglishNativeValidityMessage(event.target);
  }, true);

  const summaryTabs = document.querySelectorAll('.summary-tab');
  const summaryPanels = document.querySelectorAll('.summary-panel');
  summaryTabs.forEach((tab) => {
    tab.addEventListener('click', () => {
      const targetId = tab.dataset.target;
      summaryTabs.forEach((btn) => btn.classList.remove('is-active'));
      summaryPanels.forEach((panel) => panel.classList.add('hidden'));
      tab.classList.add('is-active');
      const target = document.getElementById(targetId);
      if (target) {
        target.classList.remove('hidden');
      }
    });
  });

  form.addEventListener('submit', (event) => {
    const hasValidationError = validateTankInputs();
    if (hasValidationError || !form.checkValidity()) {
      event.preventDefault();
      form.reportValidity();
      return;
    }
    const button = form.querySelector('button[type="submit"]');
    if (button) {
      button.disabled = true;
      button.textContent = 'Running...';
    }
  });

  const finishTarget = document.getElementById('analysis-result')
    || document.getElementById('analysis-errors');
  if (finishTarget) {
    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    window.requestAnimationFrame(() => {
      finishTarget.scrollIntoView({
        behavior: reduceMotion ? 'auto' : 'smooth',
        block: 'start',
      });
    });
  }

  const outputListForm = document.getElementById('output-list-form');
  const selectAllButton = document.getElementById('select-all-history');
  const maxSelectable = 250;

  if (outputListForm) {
    const checkboxes = () => Array.from(outputListForm.querySelectorAll('.history-checkbox'));

    if (selectAllButton) {
      selectAllButton.addEventListener('click', () => {
        const boxes = checkboxes();
        const checkedCount = boxes.filter((b) => b.checked).length;
        const shouldCheck = checkedCount !== Math.min(maxSelectable, boxes.length);
        boxes.forEach((box, index) => {
          box.checked = shouldCheck && index < maxSelectable;
        });
      });
    }

    outputListForm.addEventListener('submit', (event) => {
      const selected = checkboxes().filter((b) => b.checked);
      if (selected.length === 0) {
        event.preventDefault();
        window.alert('Select at least one history item.');
        return;
      }
      if (selected.length > maxSelectable) {
        event.preventDefault();
        window.alert(`You can select up to ${maxSelectable} files.`);
      }
    });
  }
});
