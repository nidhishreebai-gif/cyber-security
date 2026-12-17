document.addEventListener("DOMContentLoaded", () => {
  const chartCanvas = document.getElementById("traffic-chart");
  if (chartCanvas && window.trafficChartData && window.Chart) {
    new Chart(chartCanvas, {
      type: "doughnut",
      data: {
        labels: window.trafficChartData.labels,
        datasets: [{
          data: window.trafficChartData.values,
          backgroundColor: ["#36d6dc", "#ff6e78"],
          borderColor: "#0d1b2b",
          borderWidth: 5,
          hoverOffset: 7
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: "72%",
        plugins: {
          legend: {
            position: "right",
            labels: { color: "#a8bac9", usePointStyle: true, pointStyle: "circle", padding: 18, font: { size: 10 } }
          }
        }
      }
    });
  }

  const archCanvas = document.getElementById("architecture-params-chart");
  if (archCanvas && window.architectureChartData && window.Chart) {
    new Chart(archCanvas, {
      type: "bar",
      data: {
        labels: window.architectureChartData.labels,
        datasets: [{
          label: "Trainable parameters",
          data: window.architectureChartData.values,
          backgroundColor: ["#36d6dc", "#5c9dff", "#55d6a1", "#ff6e78"],
          borderRadius: 6
        }]
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false }
        },
        scales: {
          x: {
            ticks: { color: "#8ea2b7", font: { size: 10 } },
            grid: { color: "#1b3045" }
          },
          y: {
            ticks: { color: "#dbe7f0", font: { size: 10 } },
            grid: { display: false }
          }
        }
      }
    });
  }

  const accCanvas = document.getElementById("training-accuracy-chart");
  if (accCanvas && window.trainingHistoryData && window.Chart) {
    new Chart(accCanvas, {
      type: "line",
      data: {
        labels: window.trainingHistoryData.epochs.map((e) => `Epoch ${e}`),
        datasets: [
          {
            label: "Training accuracy",
            data: window.trainingHistoryData.accuracy.map((v) => +(v * 100).toFixed(2)),
            borderColor: "#36d6dc",
            backgroundColor: "#36d6dc33",
            tension: 0.25,
            pointRadius: 3
          },
          {
            label: "Validation accuracy",
            data: window.trainingHistoryData.val_accuracy.map((v) => +(v * 100).toFixed(2)),
            borderColor: "#55d6a1",
            backgroundColor: "#55d6a133",
            tension: 0.25,
            pointRadius: 3
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: "#a8bac9", font: { size: 10 } } }
        },
        scales: {
          x: { ticks: { color: "#8ea2b7", font: { size: 10 } }, grid: { color: "#1b3045" } },
          y: {
            min: 0,
            max: 100,
            ticks: { color: "#8ea2b7", font: { size: 10 }, callback: (v) => `${v}%` },
            grid: { color: "#1b3045" }
          }
        }
      }
    });
  }

  const lossCanvas = document.getElementById("training-loss-chart");
  if (lossCanvas && window.trainingHistoryData && window.Chart) {
    new Chart(lossCanvas, {
      type: "line",
      data: {
        labels: window.trainingHistoryData.epochs.map((e) => `Epoch ${e}`),
        datasets: [
          {
            label: "Training loss",
            data: window.trainingHistoryData.loss,
            borderColor: "#5c9dff",
            backgroundColor: "#5c9dff33",
            tension: 0.25,
            pointRadius: 3
          },
          {
            label: "Validation loss",
            data: window.trainingHistoryData.val_loss,
            borderColor: "#ff6e78",
            backgroundColor: "#ff6e7833",
            tension: 0.25,
            pointRadius: 3
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: "#a8bac9", font: { size: 10 } } }
        },
        scales: {
          x: { ticks: { color: "#8ea2b7", font: { size: 10 } }, grid: { color: "#1b3045" } },
          y: { ticks: { color: "#8ea2b7", font: { size: 10 } }, grid: { color: "#1b3045" } }
        }
      }
    });
  }

  const filter = document.getElementById("prediction-filter");
  const analysisTable = document.getElementById("analysis-table");
  if (filter && analysisTable) {
    filter.addEventListener("change", () => {
      analysisTable.querySelectorAll("tbody tr").forEach((row) => {
        row.hidden = filter.value !== "all" && row.dataset.prediction !== filter.value;
      });
    });
  }

  const search = document.getElementById("threat-search");
  const threatTable = document.getElementById("threat-table");
  if (search && threatTable) {
    search.addEventListener("input", () => {
      const query = search.value.toLowerCase();
      threatTable.querySelectorAll("tbody tr").forEach((row) => {
        row.hidden = !row.textContent.toLowerCase().includes(query);
      });
    });
  }

  const fileInput = document.getElementById("dataset");
  const fileName = document.getElementById("file-name");
  if (fileInput && fileName) {
    fileInput.addEventListener("change", () => {
      fileName.textContent = fileInput.files.length ? fileInput.files[0].name : "or select a file from your computer";
    });
  }
});
