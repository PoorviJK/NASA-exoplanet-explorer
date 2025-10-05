document.addEventListener('DOMContentLoaded', function() {
    const predictBtn = document.getElementById('predict-btn');
    const randomBtn = document.getElementById('random-btn');
    const interestSlider = document.getElementById('interest_level');
    const starSlider = document.getElementById('star_likeness');
    const mysterySlider = document.getElementById('mystery_level');
    const interestValue = document.getElementById('interest_value');
    const starValue = document.getElementById('star_value');
    const mysteryValue = document.getElementById('mystery_value');
    const resultCard = document.getElementById('result-card');
    const loading = document.getElementById('loading');
    const resultIcon = document.getElementById('result-icon');
    const resultTitle = document.getElementById('result-title');
    const resultDescription = document.getElementById('result-description');
    const confidenceLevel = document.getElementById('confidence-level');
    const confidenceValue = document.getElementById('confidence-value');

    // Update slider descriptions
    const interestLabels = ['1 - Boring', '2', '3', '4', '5 - Medium', '6', '7', '8', '9', '10 - Super Interesting!'];
    const starLabels = ['1 - Not star-like', '2', '3', '4', '5 - Somewhat', '6', '7', '8', '9', '10 - Very star-like!'];
    const mysteryLabels = ['1 - Not mysterious', '2', '3', '4', '5 - Somewhat', '6', '7', '8', '9', '10 - Very mysterious!'];

    interestSlider.addEventListener('input', () => {
        interestValue.textContent = interestLabels[interestSlider.value - 1];
    });

    starSlider.addEventListener('input', () => {
        starValue.textContent = starLabels[starSlider.value - 1];
    });

    mysterySlider.addEventListener('input', () => {
        mysteryValue.textContent = mysteryLabels[mysterySlider.value - 1];
    });

    // Random button - for pure fun!
    randomBtn.addEventListener('click', () => {
        interestSlider.value = Math.floor(Math.random() * 10) + 1;
        starSlider.value = Math.floor(Math.random() * 10) + 1;
        mysterySlider.value = Math.floor(Math.random() * 10) + 1;
        
        interestValue.textContent = interestLabels[interestSlider.value - 1];
        starValue.textContent = starLabels[starSlider.value - 1];
        mysteryValue.textContent = mysteryLabels[mysterySlider.value - 1];
        
        // Auto-run prediction
        setTimeout(predictExoplanet, 500);
    });

    // Convert fun inputs to technical data
    function predictExoplanet() {
        showLoading();
        
        const interest = parseInt(interestSlider.value);
        const starLike = parseInt(starSlider.value);
        const mystery = parseInt(mysterySlider.value);
        
        // Map fun inputs to technical parameters
        const technicalData = {
            pl_orbper: Math.max(0.5, 500 - (interest * 40)),
            pl_rade: Math.max(0.1, interest * 2),
            pl_bmasse: Math.max(0.1, interest * 30),
            pl_trandep: 0.001 + (mystery * 0.0005),
            pl_trandur: Math.max(1, 20 - (starLike * 1.5)),
            st_rad: 1.0,
            st_teff: 5778 + (starLike * 200),
            st_mass: 1.0,
            st_logg: 4.44
        };

        // Send to backend
        fetch('/predict', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(technicalData)
        })
        .then(response => response.json())
        .then(updateResults)
        .catch(() => alert('Space connection lost! Try again.'));
    }

    function updateResults(data) {
        hideLoading();
        
        const isExoplanet = data.prediction === 1;
        const confidence = data.confidence * 100;
        
        resultCard.classList.remove('hidden');

        if (isExoplanet) {
            resultIcon.className = 'fas fa-planet-ringed exoplanet';
            resultTitle.textContent = '🎉 YOU FOUND A PLANET!';
            resultDescription.textContent = 'Amazing! This appears to be a real exoplanet! Scientists will be thrilled!';
        } else {
            resultIcon.className = 'fas fa-times-circle false-positive';
            resultTitle.textContent = '🔍 Space Illusion';
            resultDescription.textContent = 'This seems to be a trick of light or something else cool in space!';
        }

        confidenceLevel.style.width = confidence + '%';
        confidenceValue.textContent = 'Certainty: ' + confidence.toFixed(0) + '%';
    }

    function showLoading() {
        resultCard.classList.add('hidden');
        loading.classList.remove('hidden');
    }

    function hideLoading() {
        loading.classList.add('hidden');
    }

    // Initialize slider values
    interestValue.textContent = interestLabels[4];
    starValue.textContent = starLabels[4];
    mysteryValue.textContent = mysteryLabels[4];
    
    predictBtn.addEventListener('click', predictExoplanet);
});