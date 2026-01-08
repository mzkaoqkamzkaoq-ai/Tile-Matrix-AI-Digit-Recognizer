document.addEventListener('DOMContentLoaded', () => {
    const gridContainer = document.getElementById('grid-container');
    const textOutput = document.getElementById('text-output');
    const clearBtn = document.getElementById('clear-btn');
    const copyBtn = document.getElementById('copy-btn');
    const predictionResult = document.getElementById('prediction-result');
    const confidenceBar = document.getElementById('confidence-bar');
    const trainingButtons = document.getElementById('training-buttons');
    const lossValue = document.getElementById('loss-value');
    const saveBtn = document.getElementById('save-btn');
    const resetNnBtn = document.getElementById('reset-nn-btn');
    const autoTrainBtn = document.getElementById('auto-train-btn');
    const ingestTemplatesBtn = document.getElementById('ingest-templates-btn');

    const GRID_SIZE = 16;
    const TOTAL_TILES = GRID_SIZE * GRID_SIZE;
    const HIDDEN_SIZE = 256;
    const OUTPUT_SIZE = 10;
    const LEARNING_RATE = 0.01; // Significantly lowered for stability
    const WEIGHT_DECAY = 0.0001; // Prevents "stuck" weights

    let gridState = new Float32Array(TOTAL_TILES).fill(0);

    let lastH1 = new Float32Array(HIDDEN_SIZE);
    let lastH2 = new Float32Array(HIDDEN_SIZE);
    let lastOutput = new Float32Array(OUTPUT_SIZE);

    // Experience Replay Memory
    let memory = Array.from({ length: 10 }, () => []);
    const MAX_MEMORY_PER_DIGIT = 10;

    // Drawing state
    let isDrawing = false;
    let drawMode = 1; // 1 = turn on, 0 = turn off (erase)
    let lastTileIndex = -1; // Track last tile for line interpolation

    // Neural Network Parameters and Momentum
    const nn = {
        w1: new Float32Array(TOTAL_TILES * HIDDEN_SIZE),
        b1: new Float32Array(HIDDEN_SIZE),
        w2: new Float32Array(HIDDEN_SIZE * HIDDEN_SIZE),
        b2: new Float32Array(HIDDEN_SIZE),
        w3: new Float32Array(HIDDEN_SIZE * OUTPUT_SIZE),
        b3: new Float32Array(OUTPUT_SIZE),
        // Velocities for Momentum
        vW1: new Float32Array(TOTAL_TILES * HIDDEN_SIZE),
        vB1: new Float32Array(HIDDEN_SIZE),
        vW2: new Float32Array(HIDDEN_SIZE * HIDDEN_SIZE),
        vB2: new Float32Array(HIDDEN_SIZE),
        vW3: new Float32Array(HIDDEN_SIZE * OUTPUT_SIZE),
        vB3: new Float32Array(OUTPUT_SIZE)
    };

    const MOMENTUM = 0.9;

    // Initialize weights with Xavier/He-like distribution
    function initNN() {
        function randomize(arr, fanIn) {
            const scale = Math.sqrt(2 / fanIn);
            for (let i = 0; i < arr.length; i++) {
                // Improved Xavier/He init with normal-like distribution
                arr[i] = (Math.random() + Math.random() + Math.random() - 1.5) * scale;
            }
        }
        randomize(nn.w1, TOTAL_TILES);
        randomize(nn.w2, HIDDEN_SIZE);
        randomize(nn.w3, HIDDEN_SIZE);
        // Biases start at 0
    }

    initNN();

    // Activation & Helper Functions
    const relu = (x) => Math.max(0, x);
    const reluDeriv = (x) => x > 0 ? 1 : 0;

    const softmax = (arr) => {
        const maxVal = Math.max(...arr);
        const exps = arr.map(x => {
            const val = Math.exp(x - maxVal);
            return isNaN(val) ? 0 : val;
        });
        const sumExps = exps.reduce((a, b) => a + b, 0) || 1;
        return exps.map(x => Math.max(x / sumExps, 1e-10)); // Prevent zero
    };

    function forwardPropagate(input) {
        // Layer 1
        for (let i = 0; i < HIDDEN_SIZE; i++) {
            let sum = nn.b1[i];
            for (let j = 0; j < TOTAL_TILES; j++) {
                sum += input[j] * nn.w1[i * TOTAL_TILES + j];
            }
            lastH1[i] = relu(sum);
        }

        // Layer 2
        for (let i = 0; i < HIDDEN_SIZE; i++) {
            let sum = nn.b2[i];
            for (let j = 0; j < HIDDEN_SIZE; j++) {
                sum += lastH1[j] * nn.w2[i * HIDDEN_SIZE + j];
            }
            lastH2[i] = relu(sum);
        }

        // Output Layer
        const rawOutput = new Float32Array(OUTPUT_SIZE);
        for (let i = 0; i < OUTPUT_SIZE; i++) {
            let sum = nn.b3[i];
            for (let j = 0; j < HIDDEN_SIZE; j++) {
                sum += lastH2[j] * nn.w3[i * HIDDEN_SIZE + j];
            }
            rawOutput[i] = sum;
        }

        lastOutput = new Float32Array(softmax(Array.from(rawOutput)));
        return lastOutput;
    }

    function backpropagate(input, targetDigit) {
        // One-hot encoded target
        const target = new Float32Array(OUTPUT_SIZE).fill(0);
        target[targetDigit] = 1;

        // Calculate loss (Cross-Entropy) for display
        let loss = 0;
        for (let i = 0; i < OUTPUT_SIZE; i++) {
            loss -= target[i] * Math.log(lastOutput[i] + 1e-10);
        }
        lossValue.textContent = loss.toFixed(4);

        // 1. Output layer error
        const dOutput = new Float32Array(OUTPUT_SIZE);
        for (let i = 0; i < OUTPUT_SIZE; i++) {
            dOutput[i] = lastOutput[i] - target[i];
        }

        // 2. Gradients for w3, b3
        const dH2 = new Float32Array(HIDDEN_SIZE);
        for (let i = 0; i < OUTPUT_SIZE; i++) {
            const dErr = dOutput[i];
            for (let j = 0; j < HIDDEN_SIZE; j++) {
                const weightIdx = i * HIDDEN_SIZE + j;
                dH2[j] += dErr * nn.w3[weightIdx];

                // Momentum + L2 Regularization (Weight Decay)
                nn.vW3[weightIdx] = (MOMENTUM * nn.vW3[weightIdx]) - (LEARNING_RATE * (dErr * lastH2[j] + WEIGHT_DECAY * nn.w3[weightIdx]));
                nn.w3[weightIdx] += nn.vW3[weightIdx];
            }
            nn.vB3[i] = (MOMENTUM * nn.vB3[i]) - (LEARNING_RATE * dErr);
            nn.b3[i] += nn.vB3[i];
        }

        // 3. Layer 2 error
        const dZ2 = new Float32Array(HIDDEN_SIZE);
        for (let i = 0; i < HIDDEN_SIZE; i++) {
            dZ2[i] = dH2[i] * reluDeriv(lastH2[i]);
        }

        // 4. Gradients for w2, b2
        const dH1 = new Float32Array(HIDDEN_SIZE);
        for (let i = 0; i < HIDDEN_SIZE; i++) {
            const dErr = dZ2[i];
            for (let j = 0; j < HIDDEN_SIZE; j++) {
                const weightIdx = i * HIDDEN_SIZE + j;
                dH1[j] += dErr * nn.w2[weightIdx];

                // Momentum + L2 Regularization
                nn.vW2[weightIdx] = (MOMENTUM * nn.vW2[weightIdx]) - (LEARNING_RATE * (dErr * lastH1[j] + WEIGHT_DECAY * nn.w2[weightIdx]));
                nn.w2[weightIdx] += nn.vW2[weightIdx];
            }
            nn.vB2[i] = (MOMENTUM * nn.vB2[i]) - (LEARNING_RATE * dErr);
            nn.b2[i] += nn.vB2[i];
        }

        // 5. Layer 1 error
        const dZ1 = new Float32Array(HIDDEN_SIZE);
        for (let i = 0; i < HIDDEN_SIZE; i++) {
            dZ1[i] = dH1[i] * reluDeriv(lastH1[i]);
        }

        // 6. Gradients for w1, b1
        for (let i = 0; i < HIDDEN_SIZE; i++) {
            const dErr = dZ1[i];
            for (let j = 0; j < TOTAL_TILES; j++) {
                const weightIdx = i * TOTAL_TILES + j;
                // Momentum + L2 Regularization
                nn.vW1[weightIdx] = (MOMENTUM * nn.vW1[weightIdx]) - (LEARNING_RATE * (dErr * input[j] + WEIGHT_DECAY * nn.w1[weightIdx]));
                nn.w1[weightIdx] += nn.vW1[weightIdx];
            }
            nn.vB1[i] = (MOMENTUM * nn.vB1[i]) - (LEARNING_RATE * dErr);
            nn.b1[i] += nn.vB1[i];
        }
    }

    // Weight Management logic
    function getWeights() {
        return {
            w1: Array.from(nn.w1),
            b1: Array.from(nn.b1),
            w2: Array.from(nn.w2),
            b2: Array.from(nn.b2),
            w3: Array.from(nn.w3),
            b3: Array.from(nn.b3)
        };
    }

    function setWeights(data) {
        if (!data) return;
        nn.w1.set(data.w1);
        nn.b1.set(data.b1);
        nn.w2.set(data.w2);
        nn.b2.set(data.b2);
        nn.w3.set(data.w3);
        nn.b3.set(data.b3);
    }

    function resetWeights() {
        initNN();
        nn.b1.fill(0);
        nn.b2.fill(0);
        nn.b3.fill(0);
        nn.vW1.fill(0); nn.vB1.fill(0);
        nn.vW2.fill(0); nn.vB2.fill(0);
        nn.vW3.fill(0); nn.vB3.fill(0);
        memory = Array.from({ length: 10 }, () => []);
        localStorage.removeItem('tilematrix_weights_bin');
        localStorage.removeItem('tilematrix_memory_bin');
        lossValue.textContent = '0.0000';
        runInference();
    }

    // Binary Packing for Memory Efficiency
    // 256 bits (32 bytes) vs 256 Floats (1024 bytes) = 32x compression
    function packPattern(floatArr) {
        const bytes = new Uint8Array(32);
        for (let i = 0; i < 256; i++) {
            if (floatArr[i] === 1) {
                bytes[i >> 3] |= (1 << (i & 7));
            }
        }
        return bytes;
    }

    function unpackPattern(bytes) {
        const floatArr = new Float32Array(256);
        for (let i = 0; i < 256; i++) {
            if (bytes[i >> 3] & (1 << (i & 7))) {
                floatArr[i] = 1;
            }
        }
        return floatArr;
    }

    // Memory Helpers
    function saveToMemory(digit, input) {
        const packed = packPattern(input);
        // Duplicate check on packed data is also faster
        const exists = memory[digit].some(p => p.every((val, idx) => val === packed[idx]));
        if (exists) return;

        memory[digit].push(packed);
        if (memory[digit].length > MAX_MEMORY_PER_DIGIT) {
            memory[digit].shift();
        }
    }

    // Data Augmentation: Returns a shifted version of the pattern
    function augmentPattern(floatArr, dx, dy) {
        const shifted = new Float32Array(256);
        for (let y = 0; y < 16; y++) {
            for (let x = 0; x < 16; x++) {
                const newX = x + dx;
                const newY = y + dy;
                if (newX >= 0 && newX < 16 && newY >= 0 && newY < 16) {
                    shifted[newY * 16 + newX] = floatArr[y * 16 + x];
                }
            }
        }
        return shifted;
    }

    // Memory Helpers
    function initGrid() {
        gridContainer.innerHTML = '';
        for (let i = 0; i < TOTAL_TILES; i++) {
            const tile = document.createElement('div');
            tile.classList.add('tile');
            tile.dataset.index = i;

            // Start drawing on mousedown
            tile.addEventListener('mousedown', (e) => {
                e.preventDefault();
                isDrawing = true;
                // If tile is already on, we erase; otherwise we draw
                drawMode = gridState[i] === 1 ? 0 : 1;
                lastTileIndex = i;
                setTile(i, drawMode);
            });

            // Continue drawing on mouseenter if mouse is held
            tile.addEventListener('mouseenter', () => {
                if (isDrawing) {
                    // Interpolate line from lastTileIndex to current index
                    if (lastTileIndex >= 0 && lastTileIndex !== i) {
                        drawLine(lastTileIndex, i, drawMode);
                    } else {
                        setTile(i, drawMode);
                    }
                    lastTileIndex = i;
                }
            });

            gridContainer.appendChild(tile);
        }

        // Stop drawing when mouse is released anywhere
        document.addEventListener('mouseup', () => {
            isDrawing = false;
            lastTileIndex = -1;
        });

        // Initialize Training Buttons
        trainingButtons.innerHTML = '';
        for (let i = 0; i < 10; i++) {
            const btn = document.createElement('button');
            btn.classList.add('train-btn');
            btn.textContent = i;
            btn.title = "Click to train (x5), Long press for Batch (x50)";

            const performBatchTrain = (count = 5) => {
                const packed = packPattern(gridState);
                saveToMemory(i, gridState);

                for (let step = 0; step < count; step++) {
                    // 1. Train on original
                    forwardPropagate(gridState);
                    backpropagate(gridState, i);

                    // 2. Augment: Train on slightly shifted versions (Spatial Invariance)
                    const dx = Math.floor(Math.random() * 3) - 1; // -1, 0, or 1
                    const dy = Math.floor(Math.random() * 3) - 1;
                    if (dx !== 0 || dy !== 0) {
                        const shifted = augmentPattern(gridState, dx, dy);
                        forwardPropagate(shifted);
                        // Biasing the first layer by running it twice for shifted data
                        backpropagate(shifted, i);
                    }

                    // 3. Recap from memory...
                    const otherDigits = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].filter(d => d !== i && memory[d].length > 0);
                    if (otherDigits.length > 0) {
                        const randomOther = otherDigits[Math.floor(Math.random() * otherDigits.length)];
                        const rememberedPattern = unpackPattern(memory[randomOther][Math.floor(Math.random() * memory[randomOther].length)]);
                        forwardPropagate(rememberedPattern);
                        backpropagate(rememberedPattern, randomOther);
                    }
                }
                runInference();
                btn.style.background = '#10b981';
                setTimeout(() => btn.style.background = '', 100);
            };

            let trainInterval;
            btn.addEventListener('mousedown', (e) => {
                e.preventDefault();
                if (e.shiftKey) {
                    loadTemplate(i);
                } else {
                    // Start training immediately
                    performBatchTrain(5);
                    // If held, continue batch training
                    trainInterval = setTimeout(() => {
                        performBatchTrain(50);
                    }, 500);
                }
            });

            window.addEventListener('mouseup', () => {
                clearTimeout(trainInterval);
            });

            btn.addEventListener('mouseenter', (e) => {
                if (e.buttons === 1 && !e.shiftKey) {
                    performBatchTrain(5);
                }
            });

            trainingButtons.appendChild(btn);
        }

        updateOutput();
    }

    // Set a specific tile state (used for drawing)
    function setTile(index, state) {
        if (gridState[index] === state) return;
        gridState[index] = state;
        const tiles = document.querySelectorAll('.tile');
        tiles[index].classList.toggle('active', state === 1);
        updateOutput();
        runInference();
    }

    // Draw a line between two tile indices (Bresenham's algorithm)
    function drawLine(fromIdx, toIdx, state) {
        const x0 = fromIdx % GRID_SIZE;
        const y0 = Math.floor(fromIdx / GRID_SIZE);
        const x1 = toIdx % GRID_SIZE;
        const y1 = Math.floor(toIdx / GRID_SIZE);

        const dx = Math.abs(x1 - x0);
        const dy = Math.abs(y1 - y0);
        const sx = x0 < x1 ? 1 : -1;
        const sy = y0 < y1 ? 1 : -1;
        let err = dx - dy;

        let x = x0, y = y0;
        while (true) {
            const idx = y * GRID_SIZE + x;
            setTileFast(idx, state);
            if (x === x1 && y === y1) break;
            const e2 = 2 * err;
            if (e2 > -dy) { err -= dy; x += sx; }
            if (e2 < dx) { err += dx; y += sy; }
        }
        updateOutput();
        runInference();
    }

    // Fast tile set without triggering output/inference (for batch updates)
    function setTileFast(index, state) {
        if (gridState[index] === state) return;
        gridState[index] = state;
        const tiles = document.querySelectorAll('.tile');
        tiles[index].classList.toggle('active', state === 1);
    }

    // Toggle Tile State
    function toggleTile(index) {
        gridState[index] = gridState[index] === 1 ? 0 : 1;
        const tiles = document.querySelectorAll('.tile');
        tiles[index].classList.toggle('active', gridState[index] === 1);
        updateOutput();
        runInference();
    }

    function runInference() {
        const prediction = forwardPropagate(gridState);
        const maxConfidence = Math.max(...prediction);
        const digit = prediction.indexOf(maxConfidence);

        predictionResult.textContent = digit;
        confidenceBar.style.width = `${maxConfidence * 100}%`;
    }

    // Update Text Output
    // We'll format it as a 16x16 matrix of 0s and 1s for a cool "binary logic" look
    function updateOutput() {
        let outputText = 'Matrix State:\n\n';
        for (let row = 0; row < GRID_SIZE; row++) {
            let rowText = '';
            for (let col = 0; col < GRID_SIZE; col++) {
                const index = row * GRID_SIZE + col;
                rowText += gridState[index] === 1 ? '1 ' : '0 ';
            }
            outputText += rowText.trim() + '\n';
        }

        // Also add active indices for useful "programming" output
        const activeIndices = [];
        gridState.forEach((val, idx) => {
            if (val === 1) activeIndices.push(idx);
        });

        outputText += `\nActive Indices: [${activeIndices.join(', ')}]`;

        textOutput.textContent = outputText;
    }

    // Clear Grid
    clearBtn.addEventListener('click', () => {
        gridState = new Float32Array(TOTAL_TILES).fill(0);
        const tiles = document.querySelectorAll('.tile');
        tiles.forEach(tile => tile.classList.remove('active'));
        updateOutput();
        runInference();
    });

    // Copy Output
    copyBtn.addEventListener('click', () => {
        const text = textOutput.textContent;
        navigator.clipboard.writeText(text).then(() => {
            const originalText = copyBtn.textContent;
            copyBtn.textContent = 'Copied!';
            setTimeout(() => {
                copyBtn.textContent = originalText;
            }, 2000);
        });
    });

    // Binary Serialization for localStorage Base64 efficiency
    function bufferToBase64(buffer) {
        let binary = '';
        const bytes = new Uint8Array(buffer);
        for (let i = 0; i < bytes.byteLength; i++) {
            binary += String.fromCharCode(bytes[i]);
        }
        return window.btoa(binary);
    }

    function base64ToBuffer(base64) {
        const binary = window.atob(base64);
        const bytes = new Uint8Array(binary.length);
        for (let i = 0; i < binary.length; i++) {
            bytes[i] = binary.charCodeAt(i);
        }
        return bytes.buffer;
    }

    // Save/Reset Event Listeners
    saveBtn.addEventListener('click', () => {
        // Encode weights as Base64 for maximum efficiency
        const weightData = {
            w1: bufferToBase64(nn.w1.buffer),
            b1: bufferToBase64(nn.b1.buffer),
            w2: bufferToBase64(nn.w2.buffer),
            b2: bufferToBase64(nn.b2.buffer),
            w3: bufferToBase64(nn.w3.buffer),
            b3: bufferToBase64(nn.b3.buffer)
        };

        // Encode memory as packed binary chunks
        const memoryData = memory.map(digitMem => digitMem.map(p => bufferToBase64(p.buffer)));

        localStorage.setItem('tilematrix_weights_bin', JSON.stringify(weightData));
        localStorage.setItem('tilematrix_memory_bin', JSON.stringify(memoryData));

        saveBtn.textContent = 'Saved!';
        saveBtn.classList.remove('primary-btn');
        saveBtn.style.background = '#10b981';
        setTimeout(() => {
            saveBtn.textContent = 'Save Progress';
            saveBtn.classList.add('primary-btn');
            saveBtn.style.background = '';
        }, 2000);
    });

    resetNnBtn.addEventListener('click', () => {
        if (confirm('Are you sure you want to reset all training? This will randomize all weights.')) {
            resetWeights();
        }
    });

    // We'll remove the confusing "Batch Train Current" and instead make 0-9 buttons smarter
    autoTrainBtn.style.display = 'none';

    ingestTemplatesBtn.addEventListener('click', () => {
        if (!window.DIGIT_TEMPLATES) return;

        ingestTemplatesBtn.disabled = true;
        const originalText = ingestTemplatesBtn.textContent;
        ingestTemplatesBtn.textContent = 'Ingesting Knowledge...';

        setTimeout(() => {
            const digits = Object.keys(window.DIGIT_TEMPLATES);
            const trainingSet = [];

            // Generate a balanced training set
            digits.forEach(digit => {
                const template = window.DIGIT_TEMPLATES[digit];
                const input = new Float32Array(TOTAL_TILES).fill(0);
                template.forEach(idx => input[idx] = 1);
                for (let i = 0; i < 50; i++) { // 50 samples per digit
                    trainingSet.push({ input, digit: parseInt(digit) });
                }
            });

            // Shuffle the training set (Fisher-Yates)
            for (let i = trainingSet.length - 1; i > 0; i--) {
                const j = Math.floor(Math.random() * (i + 1));
                [trainingSet[i], trainingSet[j]] = [trainingSet[j], trainingSet[i]];
            }

            // Train on the shuffled batch
            trainingSet.forEach(sample => {
                forwardPropagate(sample.input);
                backpropagate(sample.input, sample.digit);
            });

            runInference();
            ingestTemplatesBtn.textContent = 'Knowledge Ingested!';
            setTimeout(() => {
                ingestTemplatesBtn.disabled = false;
                ingestTemplatesBtn.textContent = originalText;
            }, 2000);
        }, 10);
    });

    // Helper to load a template onto the grid visually
    function loadTemplate(digit) {
        gridState.fill(0);
        const template = window.DIGIT_TEMPLATES[digit];
        if (template) {
            template.forEach(idx => gridState[idx] = 1);
        }
        const tiles = document.querySelectorAll('.tile');
        tiles.forEach((tile, idx) => {
            tile.classList.toggle('active', gridState[idx] === 1);
        });
        updateOutput();
        runInference();
    }

    // Auto-load weights and memory on start (Legacy + New Binary format support)
    try {
        const savedWeights = localStorage.getItem('tilematrix_weights_bin');
        if (savedWeights) {
            const data = JSON.parse(savedWeights);
            nn.w1.set(new Float32Array(base64ToBuffer(data.w1)));
            nn.b1.set(new Float32Array(base64ToBuffer(data.b1)));
            nn.w2.set(new Float32Array(base64ToBuffer(data.w2)));
            nn.b2.set(new Float32Array(base64ToBuffer(data.b2)));
            nn.w3.set(new Float32Array(base64ToBuffer(data.w3)));
            nn.b3.set(new Float32Array(base64ToBuffer(data.b3)));
            console.log('Binary Weights loaded');
        }

        const savedMemory = localStorage.getItem('tilematrix_memory_bin');
        if (savedMemory) {
            const parsedMemory = JSON.parse(savedMemory);
            memory = parsedMemory.map(digitMem => digitMem.map(p => new Uint8Array(base64ToBuffer(p))));
            console.log('Binary Memory loaded');
        }
    } catch (e) {
        console.error('Failed to load storage', e);
    }

    initGrid();
});
