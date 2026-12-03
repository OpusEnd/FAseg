function trace = intensity_demodulate(frame, intensity, sampleRateHz, frequencyHz, windowFrames)
%INTENSITY_DEMODULATE Trailing-window Fourier amplitude at a chosen frequency.
% Frame numbers may have gaps; any window containing a gap yields NaN.
validateattributes(frame, {'numeric'}, {'real','finite','integer','vector','nonempty'});
validateattributes(intensity, {'numeric'}, {'real','vector','numel',numel(frame)});
validateattributes(sampleRateHz, {'numeric'}, {'real','finite','scalar','positive'});
validateattributes(frequencyHz, {'numeric'}, {'real','finite','scalar','positive','<',sampleRateHz/2});
validateattributes(windowFrames, {'numeric'}, {'real','finite','scalar','integer','>=',3});
[frame, order] = sort(double(frame(:)));
assert(all(diff(frame) > 0), 'Frame numbers must be unique.');
intensity = double(intensity(order));
intensity = intensity(:);

% Split runs at gaps or nonfinite samples rather than insert synthetic frames.
valid = isfinite(intensity);
discontinuous = diff(frame) ~= 1;
starts = find(valid & [true; ~valid(1:end-1) | discontinuous]);
ends = find(valid & [~valid(2:end) | discontinuous; true]);
k = (0:windowFrames-1)';
w = (1-cos(2*pi*k/(windowFrames-1)))/2;
h = w/sum(w);
carrier = h.*exp(-2i*pi*frequencyHz*k/sampleRateHz);
amplitude = nan(size(intensity));
for r = 1:numel(starts)
    j = starts(r):ends(r);
    if numel(j) < windowFrames, continue; end
    x = intensity(j);
    a = 2*abs(filter(carrier,1,x) - filter(h,1,x)*sum(carrier));
    amplitude(j(windowFrames:end)) = a(windowFrames:end);
end
time_s = (frame-frame(1))/sampleRateHz;
trace = table(frame,time_s,intensity,amplitude, ...
    'VariableNames', {'Frame','Time_s','Intensity','Amplitude'});
end
