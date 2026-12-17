'use strict';
const form = document.getElementById('mainForm');
const panels = [...document.querySelectorAll('.step-panel')];
const steps = [...document.querySelectorAll('.step-item')];
const prev = document.getElementById('prevBtn'), next = document.getElementById('nextBtn'), submit = document.getElementById('submitBtn');
let currentStep = 0, submitting = false;
function syncVal(el, targetId) {
  const output = document.getElementById(targetId);
  if (output) output.textContent = Number(el.value).toFixed(1);
}
function showStep(i, focus = false) {
  currentStep = Math.max(0, Math.min(panels.length - 1, i));
  panels.forEach((panel, n) => {
    panel.classList.toggle('active', n === currentStep);
    panel.hidden = n !== currentStep;
    steps[n].classList.toggle('active', n === currentStep);
    steps[n].classList.toggle('completed', n < currentStep);
    if (n === currentStep) steps[n].setAttribute('aria-current','step');
    else steps[n].removeAttribute('aria-current');
  });
  document.getElementById('step-progress').value = currentStep + 1;
  document.getElementById('step-status').textContent = 'Step ' + (currentStep+1) + ' of ' + panels.length + ' · ' + steps[currentStep].querySelector('.step-label').textContent;
  prev.hidden = currentStep === 0;
  next.hidden = currentStep === panels.length-1;
  submit.hidden = currentStep !== panels.length-1;
  if (focus) {
    const heading = panels[currentStep].querySelector('h2');
    heading.tabIndex = -1; heading.focus();
  }
}
function firstInvalid(panel) {
  return [...panel.querySelectorAll('input, select, textarea')].find(el => !el.checkValidity());
}
function changeStep(direction) {
  if (direction > 0) {
    const invalid = firstInvalid(panels[currentStep]);
    if (invalid) { invalid.reportValidity(); return; }
  }
  showStep(currentStep + direction, true);
}
window.syncVal = syncVal; window.changeStep = changeStep;
form.noValidate = true;
form.addEventListener('submit', event => {
  if (submitting) { event.preventDefault(); return; }
  if (currentStep < panels.length-1) { event.preventDefault(); changeStep(1); return; }
  for (let i=0;i<panels.length;i++) {
    const invalid=firstInvalid(panels[i]);
    if (invalid) { event.preventDefault(); showStep(i); invalid.reportValidity(); return; }
  }
  submitting=true; submit.disabled=true; submit.textContent='Generating report…';
});
window.addEventListener('pageshow', () => { submitting=false; submit.disabled=false; submit.textContent='Generate my report'; });
document.querySelectorAll('input[type=range]').forEach(el => {
  const out=el.nextElementSibling;
  if(out) { syncVal(el,out.id); el.setAttribute('aria-describedby',out.id); }
});
document.documentElement.classList.add('wizard-ready');
const invalidPanel = panels.findIndex(panel => firstInvalid(panel));
showStep(invalidPanel < 0 ? 0 : invalidPanel);
