(function () {
  const steps = Array.from(document.querySelectorAll('.step'));
  const statusEl = document.getElementById('status');
  const declineNote = document.getElementById('declineNote');
  const progressEl = document.getElementById('demographicsProgress');

  function showStep(stepNum) {
    steps.forEach((step) => {
      step.classList.toggle('hidden', step.dataset.step !== String(stepNum));
    });
    if (statusEl) {
      statusEl.textContent = '';
    }
  }

  function num(id) {
    const value = document.getElementById(id).value;
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : 0;
  }

  function text(id) {
    return String(document.getElementById(id).value || '').trim();
  }

  function markError(id, hasError) {
    const el = document.getElementById(id);
    if (!el) return;
    el.classList.toggle('ev-form-error', !!hasError);
  }

  function updateDemographicsProgress() {
    const ageRaw = text('age');
    const ageNum = Number(ageRaw);
    const fields = [
      ageRaw && ageNum >= 18 && ageNum <= 100,
      !!text('gender'),
      !!text('education'),
      !!text('specialization'),
      !!text('evExperience')
    ];
    const filled = fields.filter(Boolean).length;
    progressEl.style.width = String((filled / fields.length) * 100) + '%';
  }

  ['age', 'gender', 'education', 'specialization', 'evExperience'].forEach((id) => {
    const el = document.getElementById(id);
    el.addEventListener('input', updateDemographicsProgress);
    el.addEventListener('change', updateDemographicsProgress);
  });

  document.getElementById('agreeConsent').addEventListener('click', () => {
    if (declineNote) {
      declineNote.classList.add('hidden');
    }
    showStep(2);
  });

  document.getElementById('declineConsent').addEventListener('click', () => {
    if (declineNote) {
      declineNote.classList.remove('hidden');
    }
  });

  document.getElementById('toStep3').addEventListener('click', () => {
    const ageValue = Number(text('age'));
    const errors = {
      age: !text('age') || ageValue < 18 || ageValue > 100,
      gender: !text('gender'),
      education: !text('education'),
      specialization: !text('specialization'),
      evExperience: !text('evExperience')
    };

    Object.keys(errors).forEach((key) => markError(key, errors[key]));

    if (Object.values(errors).some(Boolean)) {
      alert('Please complete all demographics fields correctly.');
      return;
    }

    showStep(3);
  });

  document.getElementById('toStep4').addEventListener('click', () => {
    const errors = {
      drivingYears: !text('drivingYears'),
      drivingFrequency: !text('drivingFrequency'),
      terrainExperience: !text('terrainExperience')
    };

    Object.keys(errors).forEach((key) => markError(key, errors[key]));

    if (Object.values(errors).some(Boolean)) {
      alert('Please complete all driving and terrain experience fields.');
      return;
    }

    showStep(4);
  });

  document.getElementById('backTo1').addEventListener('click', () => showStep(1));
  document.getElementById('backTo2From3').addEventListener('click', () => showStep(2));
  document.getElementById('backTo3').addEventListener('click', () => showStep(3));

  document.getElementById('startSession').addEventListener('click', async () => {
    const button = document.getElementById('startSession');
    button.disabled = true;
    statusEl.style.color = '#1d2b3f';
    statusEl.textContent = 'Saving intake and starting backend...';

    const payload = {
      consent: {
        accepted: true,
        timestamp_iso: new Date().toISOString()
      },
      demographics: {
        participant_id: text('participantId'),
        age: text('age'),
        gender: text('gender'),
        education: text('education'),
        specialization: text('specialization'),
        ev_experience: text('evExperience'),
        driving_years: text('drivingYears'),
        driving_frequency: text('drivingFrequency'),
        terrain_experience: text('terrainExperience')
      }
    };

    try {
      const response = await fetch('/api/start-session', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify(payload)
      });

      const result = await response.json();
      if (!response.ok || !result.ok) {
        throw new Error(result.error || 'Failed to start session');
      }

      statusEl.style.color = '#0a6e3a';
      statusEl.textContent = 'Saved. Backend is launching now. You can close this page.';
    } catch (err) {
      statusEl.style.color = '#8d2e2e';
      statusEl.textContent = 'Error: ' + (err && err.message ? err.message : String(err));
      button.disabled = false;
    }
  });

  updateDemographicsProgress();
})();
