// Frontend logic: send the photo to the backend and show what comes back.
const $ = (id) => document.getElementById(id);

$("confidence").oninput = () => {
  $("confValue").textContent = Number($("confidence").value).toFixed(2);
};

$("form").onsubmit = async (event) => {
  event.preventDefault();               // stop the page from reloading

  const data = new FormData();
  data.append("file", $("file").files[0]);
  data.append("confidence", $("confidence").value);
  data.append("normalize", $("normalize").checked);

  $("button").disabled = true;
  $("results").hidden = true;
  $("status").textContent = "Analysing...";

  try {
    const response = await fetch("/api/detect", { method: "POST", body: data });
    if (!response.ok) throw new Error("The server could not process this image.");
    const result = await response.json();

    $("potholes").textContent = result.potholes;
    $("damage").textContent = result.damage_percent + "%";
    $("severity").textContent = result.severity;
    $("resultImage").src = result.result_image;
    $("normalizedImage").src = result.normalized_image;
    $("results").hidden = false;
    $("status").textContent = "";
  } catch (error) {
    $("status").textContent = error.message;
  } finally {
    $("button").disabled = false;
  }
};
