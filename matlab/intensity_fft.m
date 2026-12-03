function spectrum = intensity_fft(intensity, sampleRateHz)
%INTENSITY_FFT One-sided Hann-windowed amplitude spectrum of a uniform trace.
% Input is a finite intensity vector with no skipped samples.
validateattributes(intensity, {'numeric'}, {'real','finite','vector','nonempty'});
validateattributes(sampleRateHz, {'numeric'}, {'real','finite','scalar','positive'});
x = double(intensity(:));
n = numel(x);
assert(n >= 3, 'At least three samples are required.');

w = (1 - cos(2*pi*(0:n-1)'/(n-1)))/2;
x = x - sum(w.*x)/sum(w);
y = fft(w.*x);
m = floor(n/2) + 1;
amplitude = 2*abs(y(1:m))/sum(w);
amplitude(1) = amplitude(1)/2;
if mod(n,2) == 0
    amplitude(end) = amplitude(end)/2;
end
frequencyHz = (0:m-1)'*double(sampleRateHz)/n;
spectrum = table(frequencyHz, amplitude, 'VariableNames', {'Frequency_Hz','Amplitude'});
end
