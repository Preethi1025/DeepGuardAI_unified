console.log("DeepGuard AI Active");

document.addEventListener("click", () => {
    fetch("http://localhost:8000/detect/")
        .then(res => console.log("Detection triggered"));
});
