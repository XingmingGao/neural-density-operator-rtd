function x=purse(M,U)
    A=M;
    f=U;
    n=length(f);
    % 生成A的对角线元素数组b
    a = zeros(1,n-1);
    b = zeros(n,1);
    c = zeros(n-1,1);
    y = zeros(n,1);
    x = zeros(n,1);
    for i=1:n
        j=i;
        b(i)=A(i,j);
    end
    % 生成A的上对角线元素数组c
    for i=1:n-1
        j=i+1;
        c(i)=A(i,j);
    end
    % 生成A的下对角线元素数组a
    for i=2:n
        j=i-1;
        a(i-1)=A(i,j);      
    end
   % 追的过程
    a=[0 a]; %注意到公式中的a是从a2开始，所以把a1=0填充数组空位。
    beta=c(1)/b(1);
    for i=2:n-1
        beta(i)=c(i)/(b(i)-a(i)*beta(i-1));
    end
    y(1)=f(1)/b(1);

    for i=2:n
        y(i)=(f(i)-a(i)*y(i-1))/(b(i)-a(i)*beta(i-1));
    end
   
    % 赶的过程
    x(n)=y(n);
    for i=n-1:-1:1
        x(i)=y(i)-beta(i)*x(i+1);
    end
end
