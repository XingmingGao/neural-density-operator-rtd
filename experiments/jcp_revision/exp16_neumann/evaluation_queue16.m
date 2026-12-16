function evaluation_queue16
p=config16;
assert(isfile(fullfile(p.data,'smoke_pass.mat')));
% A separate MATLAB process runs the serial closed-loop scans. The visible
% status includes waits for weights; waiting is never counted in solve_ms.
jobs=["TMM","corrected",p.jobs]; errors=strings(0);
for job=jobs
    try
        if ismember(job,p.jobs)
            model=fullfile(p.data,'models',job,'done.json');
            watch=tic;
            fprintf('%s waiting for %s\n',char(datetime('now')),job);
            while ~isfile(model)
                if toc(watch)>24*3600
                    error('24 h without the requested checkpoint: inspect training.log.');
                end
                pause(20);
            end
        end
        fprintf('%s running %s\n',char(datetime('now')),job);
        scan16(job,false);
        fprintf('%s completed %s\n',char(datetime('now')),job);
    catch err
        fprintf(2,'FAILED %s\n%s\n',job,getReport(err,'extended','hyperlinks','off'));
        errors(end+1)=job; %#ok<AGROW>
        if job=="TMM", rethrow(err); end
    end
end
if ~isempty(errors), error('Incomplete stages: %s',join(errors,', ')); end
summarize16;
disp('EVALUATION_COMPLETE');
end
