import React, { useState } from 'react';
import axios from 'axios';
import { UploadCloud, CheckCircle2, AlertCircle, FileSpreadsheet, Loader2 } from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';
import Dashboard from './Dashboard';

const API_BASE_URL = 'http://localhost:8000';

function App() {
  const [sessionData, setSessionData] = useState(null);

  if (sessionData) {
    return <Dashboard sessionData={sessionData} />;
  }

  return <UploadView onUploadComplete={(data) => setSessionData(data)} />;
}

function UploadView({ onUploadComplete }) {
  const [isDragActive, setIsDragActive] = useState(false);
  const [file, setFile] = useState(null);
  const [isUploading, setIsUploading] = useState(false);
  const [error, setError] = useState(null);

  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setIsDragActive(true);
    } else if (e.type === 'dragleave') {
      setIsDragActive(false);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragActive(false);

    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      const droppedFile = e.dataTransfer.files[0];
      validateAndSetFile(droppedFile);
    }
  };

  const handleFileInput = (e) => {
    if (e.target.files && e.target.files[0]) {
      validateAndSetFile(e.target.files[0]);
    }
  };

  const validateAndSetFile = (selectedFile) => {
    setError(null);
    if (!selectedFile.name.endsWith('.csv')) {
      setError("Please upload a valid CSV file.");
      return;
    }
    setFile(selectedFile);
  };

  const processUpload = async () => {
    if (!file) return;
    setIsUploading(true);
    setError(null);

    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await axios.post(`${API_BASE_URL}/api/upload`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });
      console.log('Upload OK:', res.data);
      if (res.data.session_id) {
        onUploadComplete(res.data);
      }
    } catch (err) {
      console.error(err);
      setError(err.response?.data?.detail || "An unexpected error occurred during processing.");
    } finally {
      setIsUploading(false);
    }
  };

  return (
    <div className="flex items-center justify-center min-h-screen p-6">
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        className="w-full max-w-2xl glass-card p-10 text-center relative overflow-hidden"
      >
        <div className="absolute top-0 right-0 p-4 opacity-10">
          <FileSpreadsheet size={160} />
        </div>

        <div className="relative z-10">
          <div className="mb-8">
            <h1 className="text-4xl font-extrabold text-white tracking-tight mb-3">Enterprise Intelligence</h1>
            <p className="text-slate-400 text-lg">Upload your customer dataset to run the XGBoost Churn Analytics Engine & SHAP Explainer.</p>
          </div>

          <div
            className={`border-2 border-dashed rounded-2xl p-12 transition-all duration-300 cursor-pointer ${isDragActive ? 'border-primary bg-primary/10' : 'border-slate-700 bg-slate-900/50 hover:border-slate-500'
              }`}
            onDragEnter={handleDrag}
            onDragLeave={handleDrag}
            onDragOver={handleDrag}
            onDrop={handleDrop}
            onClick={() => document.getElementById('csv-upload').click()}
          >
            <input
              type="file"
              id="csv-upload"
              className="hidden"
              accept=".csv"
              onChange={handleFileInput}
            />

            <AnimatePresence mode="wait">
              {file ? (
                <motion.div
                  key="file-selected"
                  initial={{ opacity: 0, scale: 0.9 }}
                  animate={{ opacity: 1, scale: 1 }}
                  className="flex flex-col items-center"
                >
                  <div className="p-4 bg-success/20 text-success rounded-full mb-4">
                    <CheckCircle2 size={40} />
                  </div>
                  <h3 className="text-xl font-bold text-white mb-2">{file.name}</h3>
                  <p className="text-slate-400 text-sm">{(file.size / 1024).toFixed(2)} KB • Ready for deep execution</p>
                </motion.div>
              ) : (
                <motion.div
                  key="upload-prompt"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  className="flex flex-col items-center"
                >
                  <div className="p-4 bg-slate-800 text-slate-300 rounded-full mb-4 shadow-inner">
                    <UploadCloud size={40} />
                  </div>
                  <h3 className="text-xl font-bold text-white mb-2">Drag & drop your CSV file here</h3>
                  <p className="text-slate-400 text-sm">or click to browse local files</p>
                </motion.div>
              )}
            </AnimatePresence>
          </div>

          {/* Error Message */}
          <AnimatePresence>
            {error && (
              <motion.div
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: 'auto' }}
                className="mt-6 flex items-start p-4 bg-danger/10 border border-danger/30 rounded-xl text-left"
              >
                <AlertCircle className="text-danger shrink-0 mr-3 mt-0.5" size={20} />
                <div className="text-danger/90 text-sm font-medium">{error}</div>
              </motion.div>
            )}
          </AnimatePresence>

          {/* Action Button */}
          <div className="mt-8">
            <button
              onClick={(e) => { e.stopPropagation(); processUpload(); }}
              disabled={!file || isUploading}
              className="w-full sm:w-auto px-10 py-4 bg-primary hover:bg-blue-600 disabled:bg-slate-800 disabled:text-slate-500 disabled:cursor-not-allowed text-white font-bold rounded-xl shadow-lg transition-all duration-300 flex items-center justify-center mx-auto"
            >
              {isUploading ? (
                <>
                  <Loader2 className="animate-spin mr-2" size={20} />
                  Processing ML Pipeline...
                </>
              ) : (
                <>
                  Generate Executive Dashboard
                  <i className="fas fa-arrow-right ml-2 opacity-70"></i>
                </>
              )}
            </button>
          </div>

        </div>
      </motion.div>
    </div>
  );
}

export default App;
