function [b,report]=schedule16(p,j,window)
% Refined paths use independent runs from zero, not states of another solver.
if ~window
    b=p.bias{j}; report=true(size(b));
elseif j==1
    b=[0:10:370 371:450]; report=b>=385;
elseif j==5
    b=[0:10:300 301:350]; report=b>=310;
else
    error('unexpected curve');
end
end
