document.addEventListener("DOMContentLoaded", () => {
  const stage = document.getElementById("pipeline-stage");
  const steps = Array.from(document.querySelectorAll(".pipeline-step"));
  const status = document.getElementById("animation-status");
  const startButton = document.getElementById("animation-start");
  const pauseButton = document.getElementById("animation-pause");
  const replayButton = document.getElementById("animation-replay");

  if (!stage || !steps.length || !status) {
    return;
  }

  let currentStep = 0;
  let timer = null;
  let running = false;

  const setStep = (stepIndex) => {
    currentStep = Math.max(0, Math.min(stepIndex, steps.length - 1));
    steps.forEach((step, index) => {
      step.classList.toggle("active", index === currentStep);
    });
    status.textContent = `Step ${currentStep + 1} of ${steps.length} · ${steps[currentStep].querySelector("h3").textContent}`;
  };

  const stopTimer = () => {
    if (timer) {
      window.clearInterval(timer);
      timer = null;
    }
  };

  const pause = () => {
    running = false;
    stopTimer();
    stage.classList.remove("running");
    status.textContent = `Paused · Step ${currentStep + 1} of ${steps.length}`;
  };

  const advance = () => {
    if (currentStep >= steps.length - 1) {
      pause();
      status.textContent = "Complete · Final result: Normal or Suspicious";
      return;
    }
    setStep(currentStep + 1);
  };

  const start = () => {
    if (running) {
      return;
    }
    running = true;
    stage.classList.add("running");
    stopTimer();
    timer = window.setInterval(advance, 2200);
  };

  startButton.addEventListener("click", () => {
    if (currentStep >= steps.length - 1) {
      setStep(0);
    }
    start();
  });

  pauseButton.addEventListener("click", pause);

  replayButton.addEventListener("click", () => {
    pause();
    setStep(0);
    running = true;
    stage.classList.add("running");
    timer = window.setInterval(advance, 2200);
  });

  setStep(0);
});
